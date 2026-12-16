"""Tilting sort plate driven by 3 servos on a PCA9685 board.

Layout (top view): servos A, B, C sit 120 degrees apart under the plate,
and each bin sits between two servos. To dump into a bin, the two servos
on that side go DOWN and the opposite one goes UP, so the plate tips
toward the bin.

            A
           / \\
   landfill   recycling
         /     \\
        C ----- B
         organics

Servo: Studica 75002 Multi-Mode Smart Servo in standard mode
(500-2500 us pulses, 300 degrees of travel, 6 V).
Run hardware/calibrate_servos.py to find the numbers for SERVOS below.
"""
import time

# PCA9685 channel, level ("home") angle, and the direction that lifts the
# plate: +1 if a bigger angle raises that corner, -1 if it lowers it
# (mirrored servos usually need -1). Set these with calibrate_servos.py.
SERVOS = {
    "A": {"channel": 0, "home": 150, "up": -1},
    "B": {"channel": 1, "home": 150, "up": -1},
    "C": {"channel": 2, "home": 150, "up": -1},
}
# Which pair of servos each bin sits between.
BINS = {
    "recycling": ("A", "B"),
    "organics": ("B", "C"),
    "landfill": ("C", "A"),
}
TILT_DEG = 40        # how far each servo moves from home when dumping (--tilt)
MAX_TILT_DEG = 90    # hard limit: past ~90 deg a horn arm passes straight down/up
                     # and the pushrod starts pulling the plate back the other way
DUMP_HOLD_S = 0.8    # time held tilted so the item slides off
SETTLE_S = 0.5       # time to return level before the next item
SHAKE_TIMES = 2      # quick wiggles at the end of a dump to free stuck items (0 = off)
SHAKE_DEG = 6        # size of each wiggle, in servo degrees
SHAKE_S = 0.12       # time per wiggle half
DANCE_DEG = 15       # how far the plate wobbles in the idle/QR dance
DANCE_STEP_S = 0.3   # time per dance move

PULSE_MIN_US, PULSE_MAX_US, TRAVEL_DEG = 500, 2500, 300


class Plate:
    def __init__(self, dry_run: bool = False, tilt: float = TILT_DEG):
        self.dry_run = dry_run
        self.tilt = max(0, min(MAX_TILT_DEG, tilt))
        self.kit = None
        if not dry_run:
            from adafruit_servokit import ServoKit
            self.kit = ServoKit(channels=16)
            for s in SERVOS.values():
                servo = self.kit.servo[s["channel"]]
                # match the Studica servo, not the hobby-servo defaults (180 deg)
                servo.set_pulse_width_range(PULSE_MIN_US, PULSE_MAX_US)
                servo.actuation_range = TRAVEL_DEG
        self.home()

    def _set(self, name: str, angle: float) -> None:
        angle = max(0, min(TRAVEL_DEG, angle))
        if self.dry_run:
            print(f"  servo {name} (ch{SERVOS[name]['channel']}) -> {angle:.0f} deg")
        else:
            self.kit.servo[SERVOS[name]["channel"]].angle = angle

    def home(self) -> None:
        for name, s in SERVOS.items():
            self._set(name, s["home"])

    def tilt_toward(self, bin_name: str, tilt: float | None = None) -> None:
        tilt = self.tilt if tilt is None else tilt
        down = BINS[bin_name]
        for name, s in SERVOS.items():
            direction = -1 if name in down else +1   # 2 down, 1 up
            self._set(name, s["home"] + direction * s["up"] * tilt)

    def shake(self, bin_name: str) -> None:
        """Ease off the tilt and back a few times to knock loose sticky items."""
        for _ in range(SHAKE_TIMES):
            self.tilt_toward(bin_name, self.tilt - SHAKE_DEG)
            time.sleep(SHAKE_S)
            self.tilt_toward(bin_name)
            time.sleep(SHAKE_S)

    def dump(self, bin_name: str) -> None:
        if bin_name not in BINS:
            bin_name = "landfill"
        self.tilt_toward(bin_name)
        time.sleep(DUMP_HOLD_S)
        self.shake(bin_name)
        self.home()
        time.sleep(SETTLE_S)

    def lift(self, height: float) -> None:
        """Raise (+) or lower (-) the whole plate level by moving all three corners."""
        for name, s in SERVOS.items():
            self._set(name, s["home"] + s["up"] * height)

    def dance(self, rounds: int = 2) -> None:
        """Easter egg: wobble the plate around in a circle, bob twice, go home.
        Small angles only, so it's safe with nothing on the plate."""
        for _ in range(rounds):
            for b in ("recycling", "organics", "landfill"):
                self.tilt_toward(b, DANCE_DEG)
                time.sleep(DANCE_STEP_S)
        for _ in range(2):
            self.lift(DANCE_DEG)
            time.sleep(DANCE_STEP_S)
            self.lift(-DANCE_DEG)
            time.sleep(DANCE_STEP_S)
        self.home()
        time.sleep(SETTLE_S)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Test the plate: dump into each bin.")
    ap.add_argument("--dry-run", action="store_true", help="print angles only")
    ap.add_argument("--tilt", type=float, default=TILT_DEG,
                    help=f"servo degrees from level when dumping (max {MAX_TILT_DEG})")
    ap.add_argument("--dance", action="store_true", help="just do the dance")
    args = ap.parse_args()
    plate = Plate(dry_run=args.dry_run, tilt=args.tilt)
    if args.dance:
        plate.dance()
        raise SystemExit
    for b in BINS:
        input(f"Enter to dump into {b}...")
        plate.dump(b)
    print("done")
