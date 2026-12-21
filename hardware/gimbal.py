"""Two-axis gimbal that dumps the tray into one of three bins.

A yaw servo in the base turns the whole yoke, and a tilt servo on the yoke
tips the tray. The tray dumps off either end, so yaw only has to line it up
with a bin; the sign of the tilt picks the end.

Rules this file enforces:
  - one servo moves at a time, and yaw only moves while the tray is level
  - every angle is clamped to LIMITS
  - every move is ramped (slow start, slow stop)

All numbers are in bin_config.py. Run hardware/calibrate.py first, then:

    python hardware/gimbal.py --dry-run    # print the moves, no hardware
    python hardware/gimbal.py --test       # EMPTY tray: home, each bin, home
    python hardware/gimbal.py --test --shake
    python hardware/gimbal.py --dance
"""
import json
import math
import time

import bin_config as cfg


class PCA9685:
    """Servo pulses in microseconds. The chip has 4096 steps per 20 ms, so one
    step is about 4.9 us, or 0.7 degrees on these servos."""

    def __init__(self):
        import board
        from adafruit_pca9685 import PCA9685 as Chip
        self.chip = Chip(board.I2C())
        self.chip.frequency = cfg.PWM_HZ
        self.us_per_count = 1e6 / self.chip.frequency / 4096

    def write(self, channel: int, us: float) -> None:
        self.chip.channels[channel].duty_cycle = round(us / self.us_per_count) << 4

    def read(self, channel: int):
        """The pulse being sent now, or None if the servo is off. The chip keeps
        its last pulse when our program stops, so this survives a crash."""
        count = self.chip.channels[channel].duty_cycle >> 4
        return count * self.us_per_count if count else None


def channels() -> dict:
    ch = {"yaw": cfg.YAW_CHANNEL, "tilt": cfg.TILT_CHANNEL}
    if None in ch.values() or ch["yaw"] == ch["tilt"]:
        raise SystemExit("Set YAW_CHANNEL and TILT_CHANNEL in hardware/bin_config.py first "
                         "(two different PCA9685 channels, 0-15).")
    return ch


def check_calibration(cal: dict) -> None:
    """Refuse numbers that can't be right, rather than drive into a hard stop."""
    for axis, (lo, hi) in cfg.LIMITS.items():
        ratio = cal[axis]["us_per_deg"] / cfg.NOMINAL_US_PER_DEG
        if not 0.8 < ratio < 1.2:
            raise SystemExit(f"{axis}: {cal[axis]['us_per_deg']:.2f} us/deg is far from the "
                             f"servo's {cfg.NOMINAL_US_PER_DEG:.2f}. Calibrate {axis} again.")
        for deg in (lo, hi):
            us = to_us(cal[axis], deg)
            if not cfg.PULSE_MIN_US <= us <= cfg.PULSE_MAX_US:
                raise SystemExit(f"{axis}: {deg} deg needs a {us:.0f} us pulse, outside the servo's "
                                 "range. Remount the horn so HOME is nearer 1500 us, then "
                                 "calibrate again.")


def to_us(axis_cal: dict, deg: float) -> float:
    sign = -1 if axis_cal["invert"] else 1
    return axis_cal["home_us"] + sign * deg * axis_cal["us_per_deg"]


def to_deg(axis_cal: dict, us: float) -> float:
    sign = -1 if axis_cal["invert"] else 1
    return sign * (us - axis_cal["home_us"]) / axis_cal["us_per_deg"]


def load_calibration() -> dict:
    try:
        cal = json.loads(cfg.CALIBRATION_FILE.read_text())
        check_calibration(cal)
    except FileNotFoundError:
        raise SystemExit("Not calibrated yet. Run: python hardware/calibrate.py")
    except (KeyError, TypeError, ValueError):
        raise SystemExit("The calibration is incomplete. Run: python hardware/calibrate.py")
    return cal


def ease(t: float) -> float:
    """0 to 1 with a slow start and a slow stop."""
    return t * t * (3 - 2 * t)


class Gimbal:
    def __init__(self, dry_run: bool = False, tilt: float | None = None, driver=None):
        self.dry_run = dry_run
        self.tilt = tilt               # overrides the dump angle in BINS if given
        self.pos = {"yaw": None, "tilt": None}
        if dry_run:
            print("[dry run] servos off, printing moves only")
            self.pos = {"yaw": 0.0, "tilt": 0.0}
            return
        self.channel = channels()
        self.cal = load_calibration()
        self.driver = driver or PCA9685()
        for axis in self.pos:
            us = self.driver.read(self.channel[axis])
            if us is not None:
                self.pos[axis] = to_deg(self.cal[axis], us)
        self.home()

    # ---- single-axis moves ----

    def _write(self, axis: str, deg: float) -> None:
        lo, hi = cfg.LIMITS[axis]
        deg = max(lo, min(hi, deg))
        self.driver.write(self.channel[axis], to_us(self.cal[axis], deg))
        self.pos[axis] = deg

    def _move(self, axis: str, target: float, seconds_for) -> None:
        if not math.isfinite(target):
            raise ValueError(f"bad {axis} angle: {target}")
        lo, hi = cfg.LIMITS[axis]
        target = max(lo, min(hi, target))
        start = self.pos[axis]
        if self.dry_run:
            if target != start:
                print(f"  {axis} -> {target:+.0f} deg")
            self.pos[axis] = target
            return
        if start is None:
            # Just powered up: a hobby servo can't report its position, so this
            # one move can't be ramped. Level the tray by hand before power-on.
            self._write(axis, target)
            time.sleep(1.0)
            return
        if start == target:
            return
        steps = max(1, round(max(cfg.MIN_MOVE_S, seconds_for(abs(target - start))) / cfg.STEP_S))
        for i in range(1, steps + 1):
            self._write(axis, target if i == steps else start + (target - start) * ease(i / steps))
            time.sleep(cfg.STEP_S)

    def yaw_to(self, deg: float) -> None:
        if self.pos["tilt"] != 0:
            raise RuntimeError("the tray must be level before it turns")
        self._move("yaw", deg, lambda d: d / cfg.YAW_DEG_PER_S)

    def tilt_to(self, deg: float) -> None:
        self._move("tilt", deg, lambda d: cfg.TILT_S * d / cfg.TILT_S_AT)

    def wait(self, seconds: float) -> None:
        if not self.dry_run:
            time.sleep(seconds)

    # ---- sequences ----

    def home(self) -> None:
        """Level first, then turn back, from wherever we are."""
        self.tilt_to(0)
        self.wait(cfg.LEVEL_SETTLE_S)
        self.yaw_to(0)
        self.wait(cfg.HOME_SETTLE_S)

    def dump(self, bin_name: str, shake: bool = False) -> None:
        yaw, tilt = cfg.BINS.get(bin_name, cfg.BINS["landfill"])
        if self.tilt is not None:
            tilt = math.copysign(self.tilt, tilt)
        self.tilt_to(0)
        self.yaw_to(yaw)
        self.wait(cfg.YAW_SETTLE_S)
        self.tilt_to(tilt)
        self.wait(cfg.DUMP_HOLD_S)
        if shake:
            for _ in range(cfg.SHAKE_TIMES):
                self.tilt_to(tilt + cfg.SHAKE_DEG)
                self.tilt_to(tilt - cfg.SHAKE_DEG)
            self.tilt_to(tilt)
        self.home()

    def dance(self) -> None:
        """Easter egg, for an empty tray: swing side to side, then rock."""
        for yaw in (cfg.DANCE_YAW, -cfg.DANCE_YAW) * 2:
            self.yaw_to(yaw)
        self.yaw_to(0)
        for tilt in (cfg.DANCE_TILT, -cfg.DANCE_TILT) * 2:
            self.tilt_to(tilt)
        self.home()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Test the gimbal with an EMPTY tray.")
    ap.add_argument("--test", action="store_true", help="home, each bin's dump pose, home")
    ap.add_argument("--shake", action="store_true", help="with --test: include the shake")
    ap.add_argument("--dance", action="store_true", help="just do the dance")
    ap.add_argument("--dry-run", action="store_true", help="print the moves, no hardware")
    args = ap.parse_args()
    if not (args.test or args.dance or args.dry_run):
        ap.error("pick --test, --dance or --dry-run")
    gimbal = Gimbal(dry_run=args.dry_run)
    try:
        if args.dance:
            gimbal.dance()
        else:
            for name in cfg.BINS:
                if not args.dry_run:
                    input(f"Tray empty, hands clear? Enter to dump into {name}...")
                print(name)
                gimbal.dump(name, shake=args.shake)
    except KeyboardInterrupt:
        print("\nstopping: going home")
    finally:
        gimbal.home()
    print("done, at HOME")
