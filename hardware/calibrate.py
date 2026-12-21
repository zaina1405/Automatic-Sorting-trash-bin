"""Measure the two servos and save the result to hardware/calibration.json.

    python hardware/calibrate.py             # both axes, then check directions
    python hardware/calibrate.py tilt        # redo one axis
    python hardware/calibrate.py check       # only re-check the directions
    python hardware/calibrate.py baseline    # INA219 reading for an empty tray

Keep the tray EMPTY. Level it by hand and point it at HOME before switching on
the servo power, because a servo jumps to its first position at full speed.

For each axis you jog the servo to two positions and press Enter at each:
HOME, then a known angle (+90 yaw, +55 tilt; the tilt hard stop is at 70, so
never jog it to 90). The difference gives the us per degree, and which way the
pulse went gives the invert flag. Use a phone's level app for the tilt.
"""
import json
import sys
import time

import bin_config as cfg
from gimbal import PCA9685, Gimbal, channels, check_calibration

FINE, COARSE = 1, 4     # PCA9685 steps per key press: about 0.7 and 3 degrees
KEYS = {"d": COARSE, "a": -COARSE, "c": FINE, "z": -FINE}
TARGETS = {
    "yaw": ("the tray has turned exactly 90 degrees: the +X end swings toward the compost "
            "bin and past it, until the -X end points at the trash bin"),
    "tilt": "the tray's +X end is DOWN by 55 degrees",
}


def read_key() -> str:
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def jog(driver, channel: int, us: float, lo: float, hi: float) -> float:
    """Move with the keys until Enter. Returns the pulse in microseconds."""
    print("  a / d = big step, z / c = small step, Enter = save, q = quit")
    while True:
        us = max(lo, min(hi, us))
        driver.write(channel, us)
        print(f"\r  {us:6.0f} us ", end="", flush=True)
        key = read_key()
        if key in "\r\n":
            print()
            return us
        if key == "q":
            raise SystemExit("\nnot saved")
        us += KEYS.get(key, 0) * driver.us_per_count


def calibrate(driver, axis: str, channel: int) -> dict:
    print(f"\n{axis.upper()} (channel {channel})")
    start = driver.read(channel)
    if start is None:
        input("  The servo will jump to its middle (1500 us). Hands clear, then Enter...")
        start = 1500.0
    print("  Jog until the tray is exactly at HOME " +
          ("(dead level)." if axis == "tilt" else "(long axis at 0 degrees)."))
    home = jog(driver, channel, start, cfg.PULSE_MIN_US, cfg.PULSE_MAX_US)
    angle = cfg.CAL_ANGLE[axis]
    # don't let the keys run far past the target: the frame has hard stops
    reach = (max(abs(v) for v in cfg.LIMITS[axis])) * cfg.NOMINAL_US_PER_DEG
    print(f"  Now jog until {TARGETS[axis]}.")
    there = jog(driver, channel, home, max(cfg.PULSE_MIN_US, home - reach),
                min(cfg.PULSE_MAX_US, home + reach))
    # walk back in small steps so it doesn't snap
    us = there
    while abs(us - home) > driver.us_per_count:
        us += driver.us_per_count * (1 if home > us else -1)
        driver.write(channel, us)
        time.sleep(0.02)
    driver.write(channel, home)
    return {"home_us": round(home, 2), "us_per_deg": round(abs(there - home) / angle, 4),
            "invert": there < home}


def save(cal: dict) -> None:
    cfg.CALIBRATION_FILE.write_text(json.dumps(cal, indent=2) + "\n")
    print(f"saved {cfg.CALIBRATION_FILE}")


def check_directions() -> None:
    """Small moves that prove which way + goes on each axis."""
    gimbal = Gimbal()
    cal = gimbal.cal
    for axis, move, question in (
            ("tilt", gimbal.tilt_to, "Did the tray's +X end go DOWN?"),
            ("yaw", gimbal.yaw_to, "Did the tray's +X end turn toward the COMPOST bin?")):
        input(f"\n{axis} will move +10 degrees and back. Enter...")
        move(10)
        gimbal.wait(1.0)
        move(0)
        answer = input(f"{question} [y/n]: ").strip().lower()
        if answer.startswith("n"):
            cal[axis]["invert"] = not cal[axis]["invert"]
            check_calibration(cal)
            save(cal)
            print(f"flipped {axis}. Run 'python hardware/calibrate.py check' again to confirm.")
        elif answer.startswith("y"):
            print(f"{axis} direction is right")
        else:
            print(f"no answer: {axis} left as it was, so check it again")


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in ("all", "yaw", "tilt", "check", "baseline"):
        raise SystemExit(__doc__)
    if what == "baseline":
        from weight import WeightCheck
        gimbal = Gimbal()
        input("Tray EMPTY and at HOME? Enter to weigh nothing...")
        gimbal.cal["baseline_ma"] = round(WeightCheck(gimbal).read_ma(), 1)
        print(f"empty tray: {gimbal.cal['baseline_ma']} mA")
        save(gimbal.cal)
        return
    if what != "check":
        ch, driver = channels(), PCA9685()
        try:
            cal = json.loads(cfg.CALIBRATION_FILE.read_text())
        except (OSError, ValueError):
            cal = {}
        for axis in (("tilt", "yaw") if what == "all" else (what,)):
            cal[axis] = calibrate(driver, axis, ch[axis])
        if not {"yaw", "tilt"} <= cal.keys():
            save(cal)
            raise SystemExit("now calibrate the other axis")
        check_calibration(cal)
        save(cal)
    check_directions()
    print("\nNext: python hardware/gimbal.py --test")


if __name__ == "__main__":
    main()
