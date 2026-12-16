"""Status screen: a 16x2 character LCD (HD44780).

Two ways to wire it:
  gpio  the plain 16-pin LCD wired straight to the Pi in 4-bit mode
        (pins below, RW tied to GND). This is the default.
  i2c   an LCD with a PCF8574 I2C backpack, on the same bus as the PCA9685,
        usually at 0x27 or 0x3F (check with `i2cdetect -y 1`).

    python hardware/lcd.py              # test the GPIO-wired LCD
    python hardware/lcd.py --lcd 0x27   # test an I2C backpack at 0x27
"""
import time

COLS, ROWS = 16, 2

# BCM GPIO numbers for the 4-bit wiring (physical pin in brackets).
GPIO_PINS = {
    "rs": 22,   # pin 15
    "e": 17,    # pin 11
    "d4": 25,   # pin 22
    "d5": 24,   # pin 18
    "d6": 23,   # pin 16
    "d7": 18,   # pin 12
}

# A smiley drawn across 2x2 character cells (each cell is 5x8 pixels), stored
# in the LCD's custom-character slots 0-3. The LCD has no emoji font, so we
# draw our own.
SMILEY = [
    "...####...",
    ".##....##.",
    ".#......#.",
    "#........#",
    "#..#..#..#",
    "#..#..#..#",
    "#........#",
    "#........#",
    "#........#",
    "#.#....#.#",
    "#..####..#",
    "#........#",
    ".#......#.",
    ".##....##.",
    "...####...",
    "..........",
]


def _cell(rows, left: int) -> tuple:
    """One 5x8 custom character, as the 8 row bitmaps the LCD expects."""
    return tuple(int(r[left:left + 5].replace("#", "1").replace(".", "0"), 2)
                 for r in rows)


FACE_CHARS = [_cell(SMILEY[:8], 0), _cell(SMILEY[:8], 5),     # top left, top right
              _cell(SMILEY[8:], 0), _cell(SMILEY[8:], 5)]     # bottom left, bottom right


class GpioLCD:
    """Minimal HD44780 driver for 4-bit mode over plain GPIO pins.

    Uses gpiozero, which works on the Pi 5 (RPi.GPIO does not). RW must be
    tied to GND: the LCD then never drives the data lines, so its 5 V can't
    reach the Pi's 3.3 V pins."""

    ROW_ADDR = (0x00, 0x40)

    def __init__(self, pins: dict):
        from gpiozero import DigitalOutputDevice
        self.rs = DigitalOutputDevice(pins["rs"])
        self.e = DigitalOutputDevice(pins["e"])
        self.data = [DigitalOutputDevice(pins[f"d{i}"]) for i in (4, 5, 6, 7)]
        time.sleep(0.05)                    # LCD power-up
        for _ in range(3):                  # reset into 8-bit mode...
            self._nibble(0x03)
            time.sleep(0.005)
        self._nibble(0x02)                  # ...then switch to 4-bit
        for cmd in (0x28, 0x0C, 0x06):      # 2 lines 5x8, display on, cursor off; left to right
            self.command(cmd)
        self.clear()

    def _nibble(self, value: int) -> None:
        for i, pin in enumerate(self.data):
            pin.value = (value >> i) & 1
        self.e.on()
        time.sleep(0.000001)
        self.e.off()
        time.sleep(0.0001)                  # most commands take ~40 us

    def _byte(self, value: int, is_char: bool) -> None:
        self.rs.value = is_char
        self._nibble(value >> 4)
        self._nibble(value & 0x0F)

    def command(self, cmd: int) -> None:
        self._byte(cmd, False)

    def clear(self) -> None:
        self.command(0x01)
        time.sleep(0.002)                   # clear is slow

    def create_char(self, slot: int, bitmap) -> None:
        self.command(0x40 | (slot << 3))
        for row in bitmap:
            self._byte(row, True)

    def write_line(self, row: int, text: str) -> None:
        self.command(0x80 | self.ROW_ADDR[row])
        for ch in text:
            self._byte(ord(ch) if ord(ch) < 256 else ord("?"), True)

    def close(self) -> None:
        self.clear()
        for dev in [self.rs, self.e, *self.data]:
            dev.close()


class I2cLCD:
    """LCD with a PCF8574 I2C backpack, via the RPLCD library."""

    def __init__(self, address: int):
        from RPLCD.i2c import CharLCD
        self.lcd = CharLCD("PCF8574", address, port=1, cols=COLS, rows=ROWS)
        self.lcd.clear()

    def create_char(self, slot: int, bitmap) -> None:
        self.lcd.create_char(slot, bitmap)

    def write_line(self, row: int, text: str) -> None:
        self.lcd.cursor_pos = (row, 0)
        self.lcd.write_string(text)

    def close(self) -> None:
        self.lcd.close(clear=True)


class Screen:
    """Writes two lines of text. Without hardware (dry_run) it prints instead,
    so the rest of the program runs the same on a laptop.

    kind is "gpio" for the directly wired LCD, or an I2C address like "0x27"."""

    def __init__(self, kind: str = "gpio", dry_run: bool = False):
        self.dry_run = dry_run
        self.shown = None
        self.lcd = None
        if not dry_run:
            self.lcd = GpioLCD(GPIO_PINS) if kind == "gpio" else I2cLCD(int(kind, 16))
            for slot, bitmap in enumerate(FACE_CHARS):
                self.lcd.create_char(slot, bitmap)
            self.lcd.write_line(0, " " * COLS)

    def show(self, top: str, bottom: str = "") -> None:
        # pad to the full width so old characters get overwritten, and skip
        # repeats: each write takes a few ms on the bus and makes the LCD flicker
        lines = (top[:COLS].ljust(COLS), bottom[:COLS].ljust(COLS))
        if lines == self.shown:
            return
        self.shown = lines
        if self.dry_run:
            shown = [ln.translate({0: "(", 1: ")", 2: "(", 3: ")"}) for ln in lines]
            print(f"  [lcd] {shown[0]} | {shown[1]}")
            return
        self.lcd.write_line(0, lines[0])
        self.lcd.write_line(1, lines[1])

    def idle(self) -> None:
        """Big smiley on the left, waiting message on the right."""
        self.show("\x00\x01  Ready!", "\x02\x03  Drop it in")

    def sorting(self, bin_name: str, label: str | None, conf: float,
                unsure: bool = False) -> None:
        detail = f"{label} {conf:.0%}" if label else "unknown item"
        if unsure:
            detail = f"unsure: {label}"
        self.show(f"> {bin_name.upper()}", detail)

    def close(self) -> None:
        if self.lcd:
            self.lcd.close()


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser(description="Show a test message on the LCD.")
    ap.add_argument("--lcd", default="gpio",
                    help='"gpio" for the directly wired LCD, or an I2C address like 0x27')
    args = ap.parse_args()
    screen = Screen(args.lcd)
    screen.show("Sorting bin", "LCD works!")
    print("If the screen is blank or shows solid blocks, turn the contrast knob on the back.")
    time.sleep(4)
    screen.idle()
    time.sleep(4)
    screen.sorting("recycling", "plastic", 0.87)
    time.sleep(3)
    screen.close()
