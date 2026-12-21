"""Easter eggs for when the bin is idle.

- Fun facts: the LCD switches between the smiley and a rotating fact.
- Idle dance: after a few minutes with nothing to sort, the plate dances once.
- QR dance: show the camera a QR code that says DANCE_CODE and it dances.

Every fact has its source next to it. Keep it that way if you add more: a
recycling bin that makes up recycling stats would be a bad look.
Each line is at most 16 characters to fit a 16x2 LCD.
"""
import cv2

DANCE_CODE = "trashbin:dance"

FACTS = [
    # https://www.canada.ca/content/dam/eccc/documents/pdf/corporate-info/minister-binders/2023-12-14-envi/34a%20-%20Infographics_Plastics_EN.pdf
    ("Canada recycles", "only 9% plastic"),
    ("87% of plastic", "ends in landfill"),
    # https://www.canada.ca/en/environment-climate-change/services/managing-reducing-waste/municipal-solid/waste-greenhouse-gases-canada-actions.html
    ("Landfills = 18%", "of CA methane"),
    # https://www.toronto.ca/services-payments/recycling-organics-garbage/waste-management/waste-reduction/food-waste/
    ("Avg home wastes", "$1,300 food/yr"),
    ("185 kg food/yr", "per Toronto home"),
    ("47% of food", "waste avoidable"),
    ("2.3M tonnes food", "wasted in Canada"),
    # https://globalnews.ca/news/5104582/toronto-recycling-blue-bin-contamination
    ("~30% of Blue Bin", "was trash (2019)"),
]
# the rule this bin sorts by (shown as two pages in a row)
TIPS = [("Not sure? Better", "in the garbage"), ("than spoiling a", "whole Blue Bin")]


class IdleFun:
    def __init__(self, dance_after: float = 270, page_s: float = 6.0, qr_every: int = 5):
        self.dance_after = dance_after      # seconds idle before the dance (0 = never)
        self.page_s = page_s                # seconds per LCD page
        self.qr_every = qr_every            # look for a QR code every N frames
        self.qr = cv2.QRCodeDetector()
        self.frame_no = 0
        self.idle_since = None
        self.danced = False
        self.sorted = {"recycling": 0, "organics": 0, "landfill": 0}

    def pages(self):
        n = sum(self.sorted.values())
        live = [("I've sorted", f"{n} item{'s' * (n != 1)} so far!")] if n else []
        if n:
            s = self.sorted
            live.append(("Blue Green Black", f"{s['recycling']:>3} {s['organics']:>5} {s['landfill']:>5}"))
        return FACTS + TIPS + live

    def lcd_page(self, now: float):
        """None means show the smiley; otherwise (top, bottom) text.
        Alternates smiley, fact, smiley, next fact..."""
        if self.idle_since is None:
            return None
        slot = int((now - self.idle_since) // self.page_s)
        if slot % 2 == 0:
            return None
        pages = self.pages()
        return pages[(slot // 2) % len(pages)]

    def update_idle(self, now: float, idle: bool) -> bool:
        """Call every frame. Returns True when it's time for the idle dance."""
        if not idle:
            self.idle_since, self.danced = None, False
            return False
        if self.idle_since is None:
            self.idle_since = now
        if self.dance_after and not self.danced and now - self.idle_since >= self.dance_after:
            self.danced = True
            return True
        return False

    def saw_dance_code(self, frame) -> bool:
        self.frame_no += 1
        if self.frame_no % self.qr_every:
            return False
        try:
            text, _, _ = self.qr.detectAndDecode(frame)
        except cv2.error:
            return False
        return text.strip().lower() == DANCE_CODE

    def count(self, bin_name: str) -> None:
        if bin_name in self.sorted:
            self.sorted[bin_name] += 1
