"""Measure the two servos and save the result to hardware/calibration.json.

    python hardware/calibrate.py             # both axes, then check directions
    python hardware/calibrate.py quick       # known HOME, just two yes/no questions
    python hardware/calibrate.py tilt        # redo one axis
    python hardware/calibrate.py steep       # find how far each bin's dump can tilt
    python hardware/calibrate.py check       # only re-check the directions

Yaw HOME: stand at the trash bin and face the machine. The tray is sideways to
you: a tall side wall faces you, one open end points right (the compost side,
called +X) and the other points left (the recycling side).

Keep the tray EMPTY. Level it by hand and point it at HOME before switching on
the servo power, because a servo jumps to its first position at full speed.

For each axis you say which PCA9685 channel it is on, then jog the servo
to two positions and press Enter at each: HOME, then a known angle (+90 yaw, +55 tilt; the tilt hard stop is at 70, so
never jog it to 90). The difference gives the us per degree, and which way the
pulse went gives the invert flag. Use a phone's level app for the tilt.
"""
import json
import sys
import time

import bin_config as cfg
from gimbal import PCA9685, Gimbal, check_axis, check_calibration

FINE, COARSE = 1, 4     # PCA9685 steps per key press: about 0.7 and 3 degrees
KEYS = {"d": COARSE, "a": -COARSE, "c": FINE, "z": -FINE}
TARGETS = {
    "yaw": ("the tray has turned exactly 90 degrees: the compost end swings toward the "
            "compost bin and past it, until the other end points straight at the trash bin"),
    "tilt": "the tray's compost end (right end, seen from the trash bin) is DOWN by 55 degrees",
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
        servo_deg = (us - cfg.PULSE_MIN_US) / cfg.NOMINAL_US_PER_DEG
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
        input("  The servo will jump to its middle (150 degrees). Hands clear, then Enter...")
        start = 1500.0
    print("  Jog until the tray is exactly at HOME " +
          ("(dead level)." if axis == "tilt" else "(from the trash bin: side wall facing you,\n  open ends pointing left and right)."))
    # Never jog further than the limits: the frame has hard stops, and turning
    # the yaw too far winds up the tilt servo's cable (there's no slip ring).
    # HOME can be well off the servo's middle, as long as the travel each side
    # of it still fits (check_calibration makes sure once we know which way + is).
    near, reach = (f(abs(v) for v in cfg.LIMITS[axis]) * cfg.NOMINAL_US_PER_DEG
                   for f in (min, max))
    lo, hi = cfg.PULSE_MIN_US + near, cfg.PULSE_MAX_US - near
    walk(driver, channel, start, max(lo, min(hi, start)))
    print("  (If the keys stop working before HOME, the horn has to be moved.)")
    home = jog(driver, channel, start, lo, hi)
    angle = cfg.CAL_ANGLE[axis]
    here = (home - cfg.PULSE_MIN_US) / cfg.NOMINAL_US_PER_DEG
    print(f"  Now MOVE it until {TARGETS[axis]}.")
    print(f"  The number should end up near {here + angle:.0f} or {here - angle:.0f}, "
          "depending on which way the servo turns.")
    there = jog(driver, channel, home, max(cfg.PULSE_MIN_US, home - reach),
                min(cfg.PULSE_MAX_US, home + reach))
    walk(driver, channel, there, home)
    return {"channel": channel, "home_us": round(home, 2),
            "us_per_deg": round(abs(there - home) / angle, 4),
            "invert": there < home}


def save(cal: dict) -> None:
    cfg.CALIBRATION_FILE.write_text(json.dumps(cal, indent=2) + "\n")
    print(f"saved {cfg.CALIBRATION_FILE}")


def check_directions() -> None:
    """Small moves that prove which way + goes on each axis."""
    gimbal = Gimbal()
    cal = gimbal.cal
    print("\nStand where the two front bins meet: trash on your left, compost on your right.")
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


def steep() -> None:
    """At each bin, creep past the normal tilt until just before it touches."""
    gimbal = Gimbal()
    room = min(cfg.PULSE_MAX_US - gimbal.cal["tilt"]["home_us"],
               gimbal.cal["tilt"]["home_us"] - cfg.PULSE_MIN_US)
    top = min(cfg.STEEPEST + cfg.STEEP_MARGIN, room / gimbal.cal["tilt"]["us_per_deg"])
    found = {}
    try:
        for name, (yaw, tilt) in cfg.BINS.items():
            normal = cfg.LIMITS["tilt"][1]
            input(f"\n{name}: tray EMPTY, bins in place? Enter to tip it to {normal}...")
            gimbal.yaw_to(yaw)
            sign = 1 if tilt > 0 else -1
            deg = normal
            gimbal.tilt_to(sign * deg)
            gimbal.allow_tilt(top)
            print("  d = 3 steeper, c = 1 steeper, z = 1 back, a = 3 back, q = quit\n"
                  "  Stop just BEFORE the tray touches a bin or the frame, then press Enter.")
            while True:
                print(f"\r  tilt {deg:3.0f} deg ", end="", flush=True)
                key = read_key()
                if key in "\r\n":
                    break
                if key == "q":
                    raise SystemExit("\nnot saved")
                deg = max(0, min(top, deg + {"d": 3, "c": 1, "z": -1, "a": -3}.get(key, 0)))
                gimbal.tilt_to(sign * deg)
            found[name] = round(deg - cfg.STEEP_MARGIN)
            print(f"\n  {name} will dump at {found[name]} degrees")
            gimbal.home()
    finally:
        gimbal.home()
    gimbal.cal["steep"] = found
    save(gimbal.cal)
    print("Next: python hardware/gimbal.py --test")


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in ("all", "quick", "yaw", "tilt", "check", "steep"):
        raise SystemExit(__doc__)
    if what == "steep":
        steep()
        return
    if what == "quick":
        save({axis: {"channel": cfg.USUAL_CHANNEL[axis], "home_us": cfg.QUICK_HOME_US[axis],
                     "us_per_deg": cfg.NOMINAL_US_PER_DEG, "invert": False}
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
                cal.pop("steep", None)      # measured from the old HOME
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
