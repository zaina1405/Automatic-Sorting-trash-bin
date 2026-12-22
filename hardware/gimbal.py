"""Two-axis gimbal that dumps the tray into one of three bins.

A yaw servo in the base turns the whole yoke, and a tilt servo on the yoke
tips the tray. The tray dumps off either end, so yaw only has to line it up
with a bin; the sign of the tilt picks the end.

Rules this file enforces:
  - one servo moves at a time, and yaw only moves while the tray is level
  - every angle is clamped to LIMITS
  - moves are ramped (slow start, slow stop), except that dumping stops dead
    on purpose, to throw the item off the end

All numbers are in bin_config.py. Run hardware/calibrate.py first, then:

    python hardware/gimbal.py --dry-run    # print the moves, no hardware
    python hardware/gimbal.py --test       # EMPTY tray: home, each bin, home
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


def check_axis(axis: str, axis_cal: dict) -> None:
    """Refuse numbers that can't be right, rather than drive into a hard stop."""
    # a wrong scale here would make every dump steeper or shallower than asked
    ratio = axis_cal["us_per_deg"] / cfg.US_PER_DEG[axis]
    if not 0.93 < ratio < 1.07:
        angle = cfg.CAL_ANGLE[axis]
        raise SystemExit(f"{axis}: the servo turned {ratio * angle:.0f} degrees between your two "
                         f"positions, but it should be about {angle}. Calibrate {axis} again.")
    for deg in cfg.LIMITS[axis]:
        us = to_us(axis_cal, deg)
        if not cfg.PULSE_MIN_US <= us <= cfg.PULSE_MAX_US:
            raise SystemExit(f"{axis}: {deg} deg needs a {us:.0f} us pulse, outside the servo's "
                             "range. Move the horn so HOME is nearer 1500 us, then "
                             "calibrate again.")


def check_calibration(cal: dict) -> None:
    if cal["yaw"]["channel"] == cal["tilt"]["channel"]:
        raise SystemExit("yaw and tilt are on the same channel. Calibrate again.")
    for axis in cfg.LIMITS:
        check_axis(axis, cal[axis])


def to_us(axis_cal: dict, deg: float) -> float:
    sign = -1 if axis_cal["invert"] else 1
    return axis_cal["home_us"] + sign * deg * axis_cal["us_per_deg"]


def to_deg(axis_cal: dict, us: float) -> float:
    sign = -1 if axis_cal["invert"] else 1
    return sign * (us - axis_cal["home_us"]) / axis_cal["us_per_deg"]


def load_calibration() -> dict:
    try:
        cal = json.loads(cfg.CALIBRATION_FILE.read_text())
        for axis in cfg.US_PER_DEG:
            if "measured" not in cal[axis]:
                # saved by an older version: "quick" always wrote the 300 degree scale
                cal[axis]["measured"] = abs(cal[axis]["us_per_deg"] - 2000 / 300) > 1e-6
                if axis == "yaw" and not cal[axis]["measured"]:
                    cal.pop("bin_yaw", None)
            if not cal[axis]["measured"]:       # follow TRAVEL_DEG in bin_config.py
                cal[axis]["us_per_deg"] = cfg.US_PER_DEG[axis]
        check_calibration(cal)
    except FileNotFoundError:
        raise SystemExit("Not calibrated yet. Run: python hardware/calibrate.py")
    except (KeyError, TypeError, ValueError):
        raise SystemExit("The calibration is incomplete. Run: python hardware/calibrate.py")
    return cal


def ease(t: float) -> float:
    """0 to 1 with a slow start and a slow stop."""
    return t * t * (3 - 2 * t)


def fling(t: float) -> float:
    """0 to 1, speeding up all the way, so the tray stops dead at the end."""
    return t ** 1.5


class Gimbal:
    def __init__(self, dry_run: bool = False, tilt: float | None = None, driver=None):
        self.dry_run = dry_run
        self.tilt = tilt               # dump shallower than BINS says, if given
        self.pos = {"yaw": None, "tilt": None}
        self.cal, self.limits = {}, dict(cfg.LIMITS)
        if dry_run:
            print("[dry run] servos off, printing moves only")
            self.pos = {"yaw": 0.0, "tilt": 0.0}
            return
        self.cal = load_calibration()
        for yaw in self.cal.get("bin_yaw", {}).values():
            self.allow_yaw(yaw)
        self.driver = driver or PCA9685()
        for axis in self.pos:
            us = self.driver.read(self.cal[axis]["channel"])
            if us is not None:
                self.pos[axis] = to_deg(self.cal[axis], us)
        self.home()

    def allow_yaw(self, deg: float) -> None:
        """Stretch the yaw limits to reach a hand-aimed bin."""
        low, high = cfg.AIM_LIMITS
        deg = max(low, min(high, deg))
        lo, hi = self.limits["yaw"]
        self.limits["yaw"] = (min(lo, deg), max(hi, deg))

    # ---- single-axis moves ----

    def _write(self, axis: str, deg: float) -> None:
        self.driver.write(self.cal[axis]["channel"], to_us(self.cal[axis], deg))
        self.pos[axis] = deg

    def _move(self, axis: str, target: float, speed: float, curve=ease) -> None:
        if not math.isfinite(target):
            raise ValueError(f"bad {axis} angle: {target}")
        lo, hi = self.limits[axis]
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
        seconds = abs(target - start) / speed
        if curve is ease:
            seconds = max(cfg.MIN_MOVE_S, seconds)
        steps = max(1, round(seconds / cfg.STEP_S))
        for i in range(1, steps + 1):
            self._write(axis, target if i == steps else start + (target - start) * curve(i / steps))
            time.sleep(cfg.STEP_S)

    def yaw_to(self, deg: float) -> None:
        if self.pos["tilt"] != 0:
            raise RuntimeError("the tray must be level before it turns")
        self._move("yaw", deg, cfg.YAW_DEG_PER_S)

    def tilt_to(self, deg: float) -> None:
        self._move("tilt", deg, cfg.TILT_DEG_PER_S)

    def fling_to(self, deg: float) -> None:
        self._move("tilt", deg, cfg.DUMP_DEG_PER_S, fling)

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

    def dump(self, bin_name: str) -> None:
        if bin_name not in cfg.BINS:
            bin_name = "landfill"
        yaw, tilt = cfg.BINS[bin_name]
        yaw = self.cal.get("bin_yaw", {}).get(bin_name, yaw)    # nudged by hand
        if self.tilt is not None:
            tilt = math.copysign(min(self.tilt, abs(tilt)), tilt)   # never steeper than BINS
        self.tilt_to(0)
        self.yaw_to(yaw)
        self.wait(cfg.YAW_SETTLE_S)
        self.fling_to(tilt)
        for _ in range(cfg.JERK_TIMES):
            self.tilt_to(tilt - math.copysign(cfg.JERK_DEG, tilt))
            self.fling_to(tilt)
        self.wait(cfg.DUMP_HOLD_S)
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
                gimbal.dump(name)
    except KeyboardInterrupt:
        print("\nstopping: going home")
    finally:
        gimbal.home()
    print("done, at HOME")
