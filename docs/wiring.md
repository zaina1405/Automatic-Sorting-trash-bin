# Wiring

Raspberry Pi 5 → PCA9685 16-channel servo driver → 3 × Studica 75002 servos.
The Pi only sends signals; the servos get power from a separate supply.

```
 Raspberry Pi 5 (40-pin header)          PCA9685 board
 ┌──────────────────────────┐            ┌────────────────────────────┐
 │ pin 1  3.3V  ────────────┼──────────► │ VCC   (logic power)        │
 │ pin 3  GPIO2 / SDA ──────┼──────────► │ SDA                        │
 │ pin 5  GPIO3 / SCL ──────┼──────────► │ SCL                        │
 │ pin 6  GND   ────────────┼──────────► │ GND                        │
 └──────────────────────────┘            │                            │
                                         │ V+ terminal ◄── 6 V +  ────┼── 6 V supply
                                         │ GND terminal ◄── 6 V −  ───┼── (≥ 6 A)
 USB webcam ──► any Pi USB port          │                            │
                                         │ ch0  ──► servo A           │
                                         │ ch1  ──► servo B           │
                                         │ ch2  ──► servo C           │
                                         └────────────────────────────┘
 Servo plug: black = GND (outer pin), red = V+ (middle), white = signal (PWM pin)
```

## Rules

- **Never power the servos from the Pi.** Each Studica 75002 can draw up to 1.8 A when stalled, so three can pull over 5 A, far beyond what the Pi can supply. Use a separate **6 V** supply rated **6 A or more** on the PCA9685's screw terminal.
- **Check the supply voltage before connecting.** The servo is rated 4.8–6 V; 12 V will destroy it.
- **Common ground.** The Pi's GND and the servo supply's GND must connect. Wiring Pi GND to the PCA9685's GND pin does this, because the board joins its logic and power grounds.
- **VCC is 3.3 V, not 5 V.** It powers only the PCA9685's chip, and 3.3 V keeps its I2C signals at the Pi's logic level.
- Optional: a 470–1000 µF capacitor across the V+ and GND terminals smooths current spikes when all three servos move at once.

## Pi setup

```bash
sudo raspi-config        # Interface Options → I2C → Enable, then reboot
sudo apt install -y i2c-tools
i2cdetect -y 1           # should show 40 (the PCA9685's address)
pip install adafruit-circuitpython-servokit
```

## Servo settings

The Studica 75002 uses 500–2500 µs pulses for 300° of travel (standard mode), unlike typical 180° hobby servos. `hardware/plate.py` sets this for each channel. Then:

```bash
python hardware/calibrate_servos.py   # find each servo's level angle and direction
python hardware/plate.py --dry-run     # print the angles for each bin
python hardware/plate.py               # tilt into each bin for real
```
