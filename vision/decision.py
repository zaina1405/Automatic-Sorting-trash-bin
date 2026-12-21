"""Decides when to sort and into which bin. No camera, model or servo code
here, so it can be tested on any computer (tests/test_decision.py).

TrayWatch compares the camera to a photo of the empty tray.
SortLoop turns that, plus one guess per frame, into decisions:

    waiting   not sure the tray is empty yet (startup, or after a dance)
    ready     empty tray
    settling  something is there; wait until it has been still for STILL_S
    judging   classify every frame until AGREE_FRAMES in a row agree
    sorting   decided; the caller dumps, then calls dumped()
    verify    back at HOME: is the tray empty again?
    fault     still not empty after one retry: stop until someone clears it
"""
from dataclasses import dataclass

import cv2

import bin_config as cfg

TRASH = "landfill"


class TrayWatch:
    SIZE = (160, 120)       # compare small, blurred images: fast and noise-tolerant
    PIXEL_DIFF = 25         # grey-level change that counts as "different"
    MOTION = 0.005          # changed fraction between frames that counts as moving

    def __init__(self, change: float = cfg.CHANGE, roi=cfg.TRAY_ROI):
        self.change, self.roi = change, roi
        self.reference = None
        self.reset()

    def reset(self) -> None:
        """Forget the last frame, e.g. because the tray just moved."""
        self.prev = self.still_since = None
        self.occupied, self.still_for = False, 0.0

    def _prep(self, frame):
        h, w = frame.shape[:2]
        x, y, rw, rh = self.roi
        tray = frame[int(y * h):int((y + rh) * h), int(x * w):int((x + rw) * w)]
        g = cv2.cvtColor(cv2.resize(tray, self.SIZE), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0)

    def _frac(self, a, b) -> float:
        return float((cv2.absdiff(a, b) > self.PIXEL_DIFF).mean())

    def set_reference(self, frame) -> None:
        self.reference = self._prep(frame).astype("float32")

    def update(self, now: float, frame) -> None:
        g = self._prep(frame)
        self.occupied = self._frac(g, cv2.convertScaleAbs(self.reference)) > self.change
        moving = self.prev is None or self._frac(g, self.prev) > self.MOTION
        self.prev = g
        if moving or self.still_since is None:
            self.still_since = now
        self.still_for = now - self.still_since

    def follow_light(self) -> None:
        """Blend the empty tray slowly into the reference as daylight changes."""
        cv2.accumulateWeighted(self.prev.astype("float32"), self.reference, 0.05)

    def item_box(self, frame):
        """(x, y, w, h) around whatever isn't empty tray, as fractions of the
        whole frame (x, y = centre), or None."""
        mask = cv2.absdiff(self._prep(frame), cv2.convertScaleAbs(self.reference)) > self.PIXEL_DIFF
        mask = cv2.morphologyEx(mask.astype("uint8") * 255, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        W, H = self.SIZE
        if w * h < 0.005 * W * H:
            return None
        rx, ry, rw, rh = self.roi
        return (rx + rw * (x + w / 2) / W, ry + rh * (y + h / 2) / H, rw * w / W, rh * h / H)


@dataclass
class Guess:
    """What the local model saw in one frame."""
    bin: str | None = None      # None = no item recognised
    label: str | None = None
    conf: float = 0.0
    items: int = 0              # separate items in the picture


@dataclass
class Decision:
    bin: str
    label: str | None
    conf: float
    why: str        # "agreed", "unsure", "flipping" or "several"


class SortLoop:
    def __init__(self, confidence: float = cfg.CONFIDENCE):
        self.confidence = confidence
        self.state = "waiting"
        self.retried = False

    def update(self, now: float, occupied: bool, still_for: float, guess=None):
        """Feed one frame. `guess` is only needed (and used) while judging.
        Returns a Decision, "retry", "fault", "cleared", or None."""
        still = still_for >= cfg.STILL_S
        if self.state == "fault":
            if not occupied and still_for >= cfg.CLEARED_S:
                self.state = "ready"
                return "cleared"
        elif self.state == "waiting":
            if still and not occupied:
                self.state = "ready"
        elif self.state == "verify":
            if still and not occupied:
                self.state = "ready"
            elif still and self.retried:
                self.state = "fault"
                return "fault"
            elif still:
                self.retried = True
                self.state = "sorting"
                return "retry"
        elif self.state in ("ready", "settling", "judging"):
            if not occupied:
                self.state = "ready"
            elif not still:
                self.state = "settling"
            elif self.state != "judging":
                self.state, self.start = "judging", now
                self.streak = self.several = 0
                self.streak_bin, self.seen, self.last = None, set(), Guess()
            elif guess is not None:
                return self._judge(now, guess)
        return None

    def _judge(self, now: float, g: Guess):
        if g.label:
            self.last = g
        self.several = self.several + 1 if g.items > 1 else 0
        if g.items <= 1 and g.bin and g.conf >= self.confidence:
            self.streak = self.streak + 1 if g.bin == self.streak_bin else 1
            self.streak_bin = g.bin
            self.seen.add(g.bin)
        else:
            self.streak, self.streak_bin = 0, None
        if self.several >= cfg.MULTI_FRAMES:
            return self._decide(TRASH, "several")
        if self.streak >= cfg.AGREE_FRAMES:
            return self._decide(g.bin, "agreed")
        if now - self.start >= cfg.UNSURE_S:
            return self._decide(TRASH, "flipping" if len(self.seen) > 1 else "unsure")
        return None

    def _decide(self, bin_name: str, why: str) -> Decision:
        self.state, self.retried = "sorting", False
        return Decision(bin_name, self.last.label, self.last.conf, why)

    def dumped(self) -> None:
        self.state = "verify"

    def wait_for_empty(self) -> None:
        self.state = "waiting"


def count_items(boxes) -> int:
    """Separate items among (x0, y0, x1, y1) boxes. The model often draws two
    boxes on one item, so a box mostly covered by another isn't a second one."""
    kept = []
    for b in sorted(boxes, key=_area, reverse=True):
        if all(_overlap(b, k) < 0.5 * _area(b) for k in kept):
            kept.append(b)
    return len(kept)


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap(a, b) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
