"""Centre both servos BEFORE you bolt the gimbal together.

    python hardware/zero_servos.py

Run it with the servos loose (no horn, nothing attached). Each one turns to the
middle of its travel and holds there. Fit the horns so the tray is level and
points at HOME, then press Enter to let go. The horn only fits on whole spline
teeth, so it will be slightly off; hardware/calibrate.py measures the rest.
"""
import time

import bin_config as cfg
from calibrate import ask_channel
from gimbal import PCA9685

CENTRE_US = (cfg.PULSE_MIN_US + cfg.PULSE_MAX_US) / 2


def main() -> None:
    driver = PCA9685()
    input("Servos loose, nothing attached to them? Enter to start...")
    used = []
    try:
        for axis in ("yaw", "tilt"):
            channel = ask_channel(axis)
            used.append(channel)
            driver.write(channel, CENTRE_US)
            time.sleep(1.0)
            print(f"  {axis} is centred and holding")
        print("\nNow fit both horns with the tray level and at HOME: seen from the trash bin,\n"
              "a side wall faces you and the open ends point left and right.")
        input("Enter when they're on, to let go of the servos...")
    finally:
        for channel in used:
            driver.write(channel, 0)    # no pulse = servo relaxes
    print("Done. Finish assembling, then run: python hardware/calibrate.py")


if __name__ == "__main__":
    main()
