"""Every number the sorter uses, in one place.

Angles are degrees from HOME (yaw 0, tilt 0: tray level, long axis at 0).
  + tilt lowers the tray's +X end
  + yaw  turns the tray's +X end toward the compost bin
The servo-specific numbers (pulse at HOME, us per degree, invert flags) are
measured by hardware/calibrate.py and saved in CALIBRATION_FILE, not here.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ---- servos: PCA9685 channels (0-15), printed next to each header ----
YAW_CHANNEL = None      # TODO: set this; nothing moves until it is
TILT_CHANNEL = None     # TODO: set this
CALIBRATION_FILE = REPO / "hardware" / "calibration.json"

# Studica 75002: 500-2500 us over 300 degrees. Only used to sanity-check the
# calibration and for --dry-run; real moves use the measured numbers.
PULSE_MIN_US, PULSE_MAX_US = 500, 2500
NOMINAL_US_PER_DEG = (PULSE_MAX_US - PULSE_MIN_US) / 300
PWM_HZ = 50
# Angle to calibrate each axis at. Tilt can't use 90: its hard stop is 70.
CAL_ANGLE = {"yaw": 90, "tilt": 55}

# ---- where each bin is: (yaw, tilt) ----
# organics = compost bin, landfill = trash bin (names the vision code uses)
BINS = {
    "organics":  (30, 55),      # Bin 1, at 30 degrees
    "recycling": (-30, -55),    # Bin 2, at 150 degrees (camera mast)
    "landfill":  (90, -55),     # Bin 3, at 270 degrees
}
LIMITS = {"yaw": (-35, 95), "tilt": (-65, 65)}   # every command is clamped to these

# ---- motion ----
YAW_DEG_PER_S = 60        # average speed; the eased peak is 1.5x this
TILT_S = 0.5              # time to tilt from level to TILT_S_AT degrees
TILT_S_AT = 55
MIN_MOVE_S = 0.15         # even a tiny move takes this long
STEP_S = 0.02             # time between ramp steps (one servo pulse at 50 Hz)
YAW_SETTLE_S = 0.3        # after yawing, before tilting
DUMP_HOLD_S = 1.0         # held at full tilt
LEVEL_SETTLE_S = 0.3      # after levelling, before yawing back
HOME_SETTLE_S = 0.5       # after getting home, before the camera looks
SHAKE_DEG, SHAKE_TIMES = 5, 3
DANCE_YAW, DANCE_TILT = 20, 10   # easter egg

# ---- vision: when to sort, and into what ----
CONFIDENCE = 0.70         # a guess weaker than this doesn't count
AGREE_FRAMES = 5          # same bin this many frames in a row = decided
UNSURE_S = 3.0            # not decided after this long = suspicious
STILL_S = 0.5             # the tray must be still this long first
ASK_CLOUD_IF_UNSURE = True   # with --cloud: ask it before trashing an unsure item
MULTI_CONF = 0.5          # boxes at least this sure count toward "more than one item"
MULTI_FRAMES = 3          # ...seen in this many frames in a row
CHANGE = 0.02             # fraction of the tray picture that differs = something's there
CLEARED_S = 2.0           # after a stuck-item error, empty this long = carry on
# Part of the camera picture that is the tray: (left, top, width, height) as
# fractions. Get it with: python vision/check_camera.py --pick-tray
TRAY_ROI = (0.0, 0.0, 1.0, 1.0)
EMPTY_TRAY_PHOTO = REPO / "empty_tray.png"

# ---- error alarm: LED or active buzzer on a GPIO (BCM number) ----
ALARM_PIN = None          # None = LCD and log only. The LCD uses 17 18 22 23 24 25

# ---- optional weight check (INA219 on the tilt servo's power line) ----
WEIGHT_CHECK = False
INA219_ADDRESS = 0x41     # bridge A0: its default, 0x40, is the PCA9685's address
WEIGH_TILT = 10
WEIGH_HOLD_S = 0.5
WEIGH_SAMPLES = 20
# Most extra current (mA over an empty tray) each material may draw before it
# looks suspicious. None = only print the reading. Tune with real items.
MAX_EXTRA_MA = {
    "paper": None,
    "cardboard": None,
    "plastic": None,
    "metal": None,
    "glass": None,
    "biodegradable": None,
}
