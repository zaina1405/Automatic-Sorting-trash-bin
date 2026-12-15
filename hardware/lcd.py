"""Status screen: a 16x2 character LCD with a PCF8574 I2C backpack.

It shares the I2C bus with the PCA9685 (0x40). The backpack is usually at
0x27, or 0x3F for the PCF8574A version. Run `i2cdetect -y 1` to check.

    python hardware/lcd.py              # test at 0x27
    python hardware/lcd.py --addr 0x3f
"""

COLS, ROWS = 16, 2


class Screen:
    """Writes two lines of text. Without hardware (dry_run) it prints instead,
    so the rest of the program runs the same on a laptop."""

    def __init__(self, address: int = 0x27, dry_run: bool = False):
        self.dry_run = dry_run
        self.shown = None
        self.lcd = None
        if not dry_run:
            from RPLCD.i2c import CharLCD
            self.lcd = CharLCD("PCF8574", address, port=1, cols=COLS, rows=ROWS)
            self.lcd.clear()

    def show(self, top: str, bottom: str = "") -> None:
        # pad to the full width so old characters get overwritten, and skip
        # repeats: each write takes a few ms on the bus and makes the LCD flicker
        lines = (top[:COLS].ljust(COLS), bottom[:COLS].ljust(COLS))
        if lines == self.shown:
            return
        self.shown = lines
        if self.dry_run:
            print(f"  [lcd] {lines[0]} | {lines[1]}")
            return
        self.lcd.cursor_pos = (0, 0)
        self.lcd.write_string(lines[0])
        self.lcd.cursor_pos = (1, 0)
        self.lcd.write_string(lines[1])

    def close(self) -> None:
        if self.lcd:
            self.lcd.close(clear=True)


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser(description="Show a test message on the LCD.")
    ap.add_argument("--addr", default="0x27", help="I2C address, e.g. 0x27 or 0x3f")
    args = ap.parse_args()
    screen = Screen(int(args.addr, 16))
    screen.show("Sorting bin", "LCD works!")
    print("If the screen is blank or shows solid blocks, turn the contrast knob on the back.")
    time.sleep(5)
    screen.show("RECYCLING 87%", "plastic")
    time.sleep(3)
    screen.close()
