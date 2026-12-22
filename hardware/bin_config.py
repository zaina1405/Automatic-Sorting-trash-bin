"""Every number the gimbal uses, in one place.

Stand in front, where the two front bins meet. HOME (yaw 0, tilt 0) is the tray
level, with the strong open end pointing straight at you.
  + yaw  swings the near end to your right
  + tilt lowers the near end
The servo-specific numbers (PCA9685 channel, pulse at HOME, us per degree,
invert flag) are measured by hardware/calibrate.py and saved in
CALIBRATION_FILE, not here.
"""
from pathlib import Path

CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration.json"

PULSE_MIN_US, PULSE_MAX_US = 500, 2500
# How far each servo turns from the shortest pulse to the longest. Studica lists
# 300 for the 75002, but the yaw one falls short, as if it were a 270 servo.
# If the yaw stops short, lower its number; if it goes past, raise it. (The tilt
# angles below were tuned by eye with 300, so leave that one alone.)
TRAVEL_DEG = {"yaw": 270, "tilt": 300}
US_PER_DEG = {axis: (PULSE_MAX_US - PULSE_MIN_US) / deg for axis, deg in TRAVEL_DEG.items()}
PWM_HZ = 50
USUAL_CHANNEL = {"yaw": 0, "tilt": 1}   # offered as the default when calibrating
# Where HOME was found on the assembled gimbal (us), for "calibrate.py quick".
# Measure again with a full calibration if a horn ever comes off.
QUICK_HOME_US = {"yaw": 1500, "tilt": 1559}
# Angle to calibrate each axis at.
CAL_ANGLE = {"yaw": 60, "tilt": 55}

# ---- where each bin is: (yaw, tilt) ----
# organics = compost bin, landfill = trash bin (names the vision code uses)
# The end nearest you at HOME is the strong one: it tips to 80, the other touches at 70.
BINS = {
    "recycling": (60, 80),      # front right, strong end
    "landfill":  (-60, 80),     # front left, strong end
    "organics":  (0, -65),      # back, weak end: it already points there
}
# The yaw servo turns 45 degrees left of its middle but 115 right, so the yoke goes on
# with HOME this far right of the middle ("calibrate.py refit"). Then 60 fits both ways.
HOME_RIGHT_OF_MIDDLE = 35
# The tilt servo's cable crosses the yaw axis with no slip ring, so the yaw limits
# also cap how far it can twist. Don't widen them without re-checking the slack.
AIM_LIMITS = (-80, 80)     # how far "calibrate.py aim" may nudge a bin, by hand
LIMITS = {"yaw": (-65, 65), "tilt": (-80, 80)}   # every command is clamped to these

# ---- motion ----
YAW_DEG_PER_S = 120       # average speed; the eased peak is 1.5x this
TILT_DEG_PER_S = 110      # average speed of gentle tilts, like coming back to level
DUMP_DEG_PER_S = 200      # average speed when dumping: speeds up all the way, then stops
                          # dead, so the item keeps going. The servo tops out near 300.
MIN_MOVE_S = 0.15         # even a tiny move takes this long
STEP_S = 0.02             # time between ramp steps (one servo pulse at 50 Hz)
YAW_SETTLE_S = 0.3        # after yawing, before tilting
DUMP_HOLD_S = 1.0         # held at full tilt
LEVEL_SETTLE_S = 0.3      # after levelling, before yawing back
HOME_SETTLE_S = 0.5       # after getting home, before the camera looks
JERK_DEG, JERK_TIMES = 20, 3    # then ease back this far and slam forward again (0 = off)
DANCE_YAW, DANCE_TILT = 20, 10   # easter egg
