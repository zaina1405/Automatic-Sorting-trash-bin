"""Every number the gimbal uses, in one place.

Stand in front, where the two front bins meet. HOME (yaw 0, tilt 0) is the tray
level, with one open end pointing straight at you and the tilt servo on your left.
  + yaw  swings the near end to your right
  + tilt lowers the near end
The servo-specific numbers (PCA9685 channel, pulse at HOME, us per degree,
invert flag) are measured by hardware/calibrate.py and saved in
CALIBRATION_FILE, not here.
"""
from pathlib import Path

CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration.json"

# Studica 75002: 500-2500 us over 300 degrees. Only used to sanity-check the
# calibration and for --dry-run; real moves use the measured numbers.
PULSE_MIN_US, PULSE_MAX_US = 500, 2500
NOMINAL_US_PER_DEG = (PULSE_MAX_US - PULSE_MIN_US) / 300
PWM_HZ = 50
USUAL_CHANNEL = {"yaw": 0, "tilt": 1}   # offered as the default when calibrating
# Where HOME was found on the assembled gimbal (us), for "calibrate.py quick".
# Measure again with a full calibration if a horn ever comes off.
QUICK_HOME_US = {"yaw": 1500, "tilt": 1559}
# Angle to calibrate each axis at.
CAL_ANGLE = {"yaw": 60, "tilt": 55}

# ---- where each bin is: (yaw, tilt) ----
# organics = compost bin, landfill = trash bin (names the vision code uses)
BINS = {
    "recycling": (60, 80),      # front right
    "landfill":  (-60, 80),     # front left
    "organics":  (0, -65),      # back: the far end already points at it. The tray
}                               # touches something at 70 here, so stop short
# The tilt servo's cable crosses the yaw axis with no slip ring, so the yaw limits
# also cap how far it can twist. Don't widen them without re-checking the slack.
AIM_LIMITS = (-115, 115)   # how far "calibrate.py aim" may nudge a bin, by hand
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
