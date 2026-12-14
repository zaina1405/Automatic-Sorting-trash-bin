"""Find each servo's level angle and direction, one servo at a time.

    python hardware/calibrate_servos.py

Pick a servo, then nudge it with + / - (or type an angle) and watch the
plate. Write the level angle into SERVOS["home"] in hardware/plate.py, and
note whether a BIGGER angle lifts that corner (up = +1) or lowers it (-1).
Start with the plate horn detached if you're unsure, so nothing binds.
"""
from adafruit_servokit import ServoKit

from plate import PULSE_MAX_US, PULSE_MIN_US, SERVOS, TRAVEL_DEG

kit = ServoKit(channels=16)
for s in SERVOS.values():
    kit.servo[s["channel"]].set_pulse_width_range(PULSE_MIN_US, PULSE_MAX_US)
    kit.servo[s["channel"]].actuation_range = TRAVEL_DEG

name = input(f"Servo to calibrate {list(SERVOS)}: ").strip().upper()
ch = SERVOS[name]["channel"]
angle = SERVOS[name]["home"]
kit.servo[ch].angle = angle
print("Commands: + / - (5 deg), ++ / -- (1 deg), a number (go to angle), q (quit)")
while True:
    cmd = input(f"servo {name} ch{ch} at {angle} deg > ").strip()
    if cmd == "q":
        break
    step = {"+": 5, "-": -5, "++": 1, "--": -1}.get(cmd)
    if step is not None:
        angle += step
    elif cmd.replace(".", "", 1).isdigit():
        angle = float(cmd)
    else:
        continue
    angle = max(0, min(TRAVEL_DEG, angle))
    kit.servo[ch].angle = angle
print(f'Set SERVOS["{name}"]["home"] = {angle} in hardware/plate.py')
