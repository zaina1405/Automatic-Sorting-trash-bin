"""Measure the two servos and save the result to hardware/calibration.json.

    python hardware/calibrate.py             # both axes, then check directions
    python hardware/calibrate.py quick       # known HOME, just two yes/no questions
    python hardware/calibrate.py tilt        # redo one axis
    python hardware/calibrate.py aim         # line up HOME and every bin by eye
    python hardware/calibrate.py aim recycling   # or just one of them
    python hardware/calibrate.py refit       # put the yoke back on in the right place
    python hardware/calibrate.py check       # only re-check the directions

Yaw HOME: stand in front, where the two front bins meet. The strong end of
the tray (the one that tips further) points straight at you.

Keep the tray EMPTY. Level it by hand and point it at HOME before switching on
the servo power, because a servo jumps to its first position at full speed.

For each axis you say which PCA9685 channel it is on, then jog the servo
to two positions and press Enter at each: HOME, then a known angle (+60 yaw,
+55 tilt). The difference gives the us per degree, and which way the
pulse went gives the invert flag. Use a phone's level app for the tilt.
"""
import json
import sys
import time

import bin_config as cfg
from gimbal import PCA9685, Gimbal, check_axis, check_calibration, to_deg, to_us

FINE, COARSE = 1, 4     # PCA9685 steps per key press: about 0.7 and 3 degrees
KEYS = {"d": COARSE, "a": -COARSE, "c": FINE, "z": -FINE}
TARGETS = {
    "yaw": "the open end nearest you points at the middle of the front right bin",
    "tilt": "the open end nearest you is DOWN by 55 degrees",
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


def jog(driver, axis: str, channel: int, us: float, lo: float, hi: float) -> float:
    """Move with the keys until Enter. Returns the pulse in microseconds."""
    print("  a / d = big step, z / c = small step, Enter = save, q = quit")
    while True:
        us = max(lo, min(hi, us))
        driver.write(channel, us)
        servo_deg = (us - cfg.PULSE_MIN_US) / cfg.US_PER_DEG[axis]
        print(f"\r  servo at {servo_deg:5.1f} deg ({us:.0f} us)  ", end="", flush=True)
        key = read_key()
        if key in "\r\n":
            print()
            return us
        if key == "q":
            raise SystemExit("\nnot saved")
        us += KEYS.get(key, 0) * driver.us_per_count


def ask_channel(axis: str) -> int:
    while True:
        usual = cfg.USUAL_CHANNEL[axis]
        answer = input(f"  Which PCA9685 channel is the {axis} servo on, 0-15? "
                       f"[Enter = {usual}]: ").strip() or str(usual)
        if answer.isdigit() and int(answer) < 16:
            return int(answer)


def walk(driver, channel: int, us: float, target: float) -> None:
    """Go to a pulse in small steps, so it doesn't snap."""
    while abs(us - target) > driver.us_per_count:
        us += driver.us_per_count * (1 if target > us else -1)
        driver.write(channel, us)
        time.sleep(0.02)
    driver.write(channel, target)


def calibrate(driver, axis: str) -> dict:
    print(f"\n{axis.upper()}")
    channel = ask_channel(axis)
    start = driver.read(channel)
    if start is None:
        input("  The servo will jump to its middle. Hands clear, then Enter...")
        start = 1500.0
    print("  Jog until the tray is exactly at HOME " +
          ("(dead level)." if axis == "tilt" else "(standing in front:\n  the strong open end pointing straight at you)."))
    # Never jog further than the limits: the frame has hard stops, and turning
    # the yaw too far winds up the tilt servo's cable (there's no slip ring).
    # HOME can be well off the servo's middle, as long as the travel each side
    # of it still fits (check_calibration makes sure once we know which way + is).
    near, reach = (f(abs(v) for v in cfg.LIMITS[axis]) * cfg.US_PER_DEG[axis]
                   for f in (min, max))
    lo, hi = cfg.PULSE_MIN_US + near, cfg.PULSE_MAX_US - near
    walk(driver, channel, start, max(lo, min(hi, start)))
    print("  (If the keys stop working before HOME, the horn has to be moved.)")
    home = jog(driver, axis, channel, start, lo, hi)
    angle = cfg.CAL_ANGLE[axis]
    here = (home - cfg.PULSE_MIN_US) / cfg.US_PER_DEG[axis]
    print(f"  Now MOVE it until {TARGETS[axis]}.")
    print(f"  The number should end up near {here + angle:.0f} or {here - angle:.0f}, "
          "depending on which way the servo turns.")
    there = jog(driver, axis, channel, home, max(cfg.PULSE_MIN_US, home - reach),
                min(cfg.PULSE_MAX_US, home + reach))
    walk(driver, channel, there, home)
    return {"channel": channel, "home_us": round(home, 2), "measured": True,
            "us_per_deg": round(abs(there - home) / angle, 4),
            "invert": there < home}


def save(cal: dict) -> None:
    cfg.CALIBRATION_FILE.write_text(json.dumps(cal, indent=2) + "\n")
    print(f"saved {cfg.CALIBRATION_FILE}")


def check_directions() -> None:
    """Small moves that prove which way + goes on each axis."""
    gimbal = Gimbal()
    cal = gimbal.cal
    print("\nStand where the two front bins meet: trash on your left, the other one on your right.")
    for axis, move, question in (
            ("tilt", gimbal.tilt_to, "Did the open end nearest YOU go DOWN?"),
            ("yaw", gimbal.yaw_to, "Did the open end nearest YOU swing to your RIGHT?")):
        while True:
            input(f"\nPress Enter, then watch: the {axis} moves a little and comes back...")
            move(10)
            gimbal.wait(1.0)
            move(0)
            answer = input(f"{question} [y/n, or Enter to see it again]: ").strip().lower()
            if answer.startswith("y"):
                print(f"{axis} is right")
                break
            if answer.startswith("n"):
                cal[axis]["invert"] = not cal[axis]["invert"]
                check_calibration(cal)
                save(cal)
                print(f"flipped {axis}. Once more to confirm:")


AIM_AT = {
    "home": "the open end nearest you points STRAIGHT AT YOU, over the gap",
    "recycling": "that same end points at the middle of the front RIGHT bin",
    "landfill": "that same end points at the middle of the front LEFT bin",
    "organics": "the far open end points at the middle of the BACK bin",
}


def aim(names: list) -> None:
    """Line the tray up with HOME and each bin by eye, saving each one."""
    if not set(names) <= AIM_AT.keys():
        raise SystemExit(f"pick from: {', '.join(AIM_AT)}")
    gimbal = Gimbal()
    print("Tray EMPTY. Stand in front, where the two front bins meet.\n"
          "a / d = 3 degrees left / right, z / c = 1 degree, Enter = save, q = stop here")
    try:
        for n, name in enumerate(names, 1):
            input(f"\n{n}/{len(names)} {name.upper()}: press Enter and it turns there...")
            aim_one(gimbal, name)
    finally:
        gimbal.home()
    print("\nAll saved. Next: python hardware/gimbal.py --test")


def aim_one(gimbal, name: str) -> None:
    cal = gimbal.cal
    deg = cal.get("bin_yaw", {}).get(name, cfg.BINS.get(name, (0, 0))[0])
    for limit in cfg.AIM_LIMITS:
        gimbal.allow_yaw(limit)
    gimbal.yaw_to(deg)
    print(f"  Nudge it until {AIM_AT[name]}, then press Enter.")
    while True:
        print(f"\r  turned {deg:+4.0f} degrees from HOME ", end="", flush=True)
        key = read_key()
        if key in "\r\n":
            break
        if key == "q":
            raise SystemExit(f"\n{name} not saved")
        new = deg + {"a": -3, "d": 3, "z": -1, "c": 1}.get(key, 0)
        if cfg.PULSE_MIN_US <= to_us(cal["yaw"], new) <= cfg.PULSE_MAX_US:
            gimbal.yaw_to(new)
            deg = gimbal.pos["yaw"]
    print()
    if name == "home":
        # what we call 0 is now here; nudged bins were measured from the old 0
        cal["yaw"]["home_us"] = to_us(cal["yaw"], deg)
        cal.pop("bin_yaw", None)
        gimbal.pos["yaw"] = 0.0
        check_calibration(cal)
    else:
        cal.setdefault("bin_yaw", {})[name] = deg
    save(cal)


def refit() -> None:
    """Hold the yaw servo where HOME should be while the yoke goes back on."""
    input("Lift the yoke OFF the yaw servo first. Off? Enter to move the bare servo...")
    gimbal = Gimbal()
    cal = gimbal.cal
    middle = (cfg.PULSE_MIN_US + cfg.PULSE_MAX_US) / 2
    old_home = cal["yaw"]["home_us"]
    cal["yaw"]["home_us"] = to_us({**cal["yaw"], "home_us": middle}, cfg.HOME_RIGHT_OF_MIDDLE)
    cal.pop("bin_yaw", None)
    check_calibration(cal)
    gimbal.pos["yaw"] = to_deg(cal["yaw"], old_home)    # where it is, seen from the new HOME
    gimbal.home()
    save(cal)
    print("\nThe servo is holding at the new HOME. Don't turn its shaft.\n"
          "Put the yoke back on with the tray's STRONG end (the one that tips further)\n"
          "pointing straight at you, over the gap between the two front bins.")
    input("Yoke on and wire slack? Enter...")
    check_directions()
    print("\nNow line up each position.")
    aim(list(AIM_AT))


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in ("all", "quick", "yaw", "tilt", "check", "aim", "refit"):
        raise SystemExit(__doc__)
    if what == "refit":
        refit()
        return
    if what == "aim":
        aim(sys.argv[2:] or list(AIM_AT))
        return
    if what == "quick":
        save({axis: {"channel": cfg.USUAL_CHANNEL[axis], "home_us": cfg.QUICK_HOME_US[axis],
                     "us_per_deg": cfg.US_PER_DEG[axis], "measured": False,
                     "invert": False}
              for axis in ("yaw", "tilt")})
    elif what != "check":
        driver = PCA9685()
        try:
            cal = json.loads(cfg.CALIBRATION_FILE.read_text())
        except (OSError, ValueError):
            cal = {}
        for axis in (("tilt", "yaw") if what == "all" else (what,)):
            while True:
                cal[axis] = calibrate(driver, axis)
                cal.pop("bin_yaw", None)      # measured from the old HOME
                try:
                    check_axis(axis, cal[axis])
                    break
                except SystemExit as problem:   # redo just this one
                    print(f"\n  {problem}")
        if not {"yaw", "tilt"} <= cal.keys():
            save(cal)
            raise SystemExit("now calibrate the other axis")
        check_calibration(cal)
        save(cal)
    check_directions()
    print("\nNext: python hardware/gimbal.py --test")


if __name__ == "__main__":
    main()
