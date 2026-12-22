"""Send both servos to 150 degrees, the middle of their 300 degree travel.

    python hardware/zero_servos.py          # both
    python hardware/zero_servos.py yaw      # just one

Works with the gimbal assembled: the horns can stay on. The tray doesn't have
to end up level or straight, because hardware/calibrate.py measures how far off
it is and saves the offset. Empty the tray and keep your hands clear: a servo
can't report where it is, so this first move is at full speed.
"""
import sys
import time

import bin_config as cfg
from calibrate import ask_channel
from gimbal import PCA9685

CENTRE_US = (cfg.PULSE_MIN_US + cfg.PULSE_MAX_US) / 2


def main() -> None:
    driver = PCA9685()
    axes = sys.argv[1:] or ["tilt", "yaw"]
    if not set(axes) <= {"tilt", "yaw"}:
        raise SystemExit(__doc__)
    for axis in axes:
        print(f"\n{axis.upper()}")
        channel = ask_channel(axis)
        input("  Hands clear? Enter to go to 150 degrees...")
        ok = False
        try:
            driver.write(channel, CENTRE_US)
            time.sleep(1.0)
            ok = input("  Did it stop without hitting or straining on anything? [y/n]: "
                       ).strip().lower().startswith("y")
        finally:
            if not ok:
                driver.write(channel, 0)    # no pulse = servo relaxes
        if not ok:
            raise SystemExit(f"  Let go of the {axis} servo. At 150 degrees it runs into the "
                             "frame, so this horn does have to be moved.")
        print(f"  {axis} is at 150 degrees and holding")
    print("\nHolding. Next: python hardware/calibrate.py (or 'calibrate.py aim home' if it was "
          "calibrated before)")


if __name__ == "__main__":
    main()
