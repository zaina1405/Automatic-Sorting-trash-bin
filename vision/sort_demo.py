"""Sort with your trained model and collect new training data as you go.

Runs a YOLO detector you trained (for example on the GARBAGE CLASSIFICATION 3
dataset), shows boxes and the chosen bin, and lets you confirm or correct each
decision. Every confirmed or corrected item is saved as a ready-to-train
image + YOLO label, so the bin builds its own dataset from real use.

    python vision/sort_demo.py --model best.pt
    python vision/sort_demo.py --model best.pt --no-feedback   # just sort
    python vision/sort_demo.py --model best.pt --auto          # hands-free
    python vision/sort_demo.py --model best.pt --auto --servo  # and tilt the plate
    python vision/sort_demo.py --model best.pt --auto --servo --no-feedback \
        --lcd --headless                                       # no monitor needed

Keys in the camera window:
    SPACE  sort the current item now, then answer in the terminal
    q      quit

    r      (auto mode) re-capture the empty-plate reference

Auto mode (--auto) waits for the model to see something, then watches it for
--hold seconds (3) and sorts into the bin most frames agreed on. A box that
keeps flickering in and out is ignored as a hallucination, and frames that
can't agree send the item to landfill. After a sort it waits --cooldown
seconds (5) before looking again.

--trigger motion instead compares each frame to a photo of the empty plate
(taken at startup), so it also catches items the model can't box at all.
It needs the camera fixed on the plate with steady lighting.

Saved under --log-dir (default: collected/):
    images/*.jpg, labels/*.txt   YOLO-format training data
    unlabeled/*.jpg              misses with no usable box: label these by hand
    decisions.csv                every decision, for measuring real accuracy

In auto mode, every sort also saves the photo taken just before the plate
tilts (turn off with --no-photo-log). With --cloud, the cloud model names the
item's material too: when it is sure and agrees with its own bin choice, the
photo is saved to images/ + labels/ with the local model's box and the cloud's
class, ready for training/retrain.py. Everything else goes to unlabeled/.
Each sort is logged in sorts.csv.

Easter eggs in auto mode (vision/idle_fun.py, turn off with --no-fun): while
idle the LCD alternates the smiley with recycling facts and a sort counter,
the plate dances once after --idle-dance seconds (270) of nothing, and it
dances whenever the camera sees a QR code that says "trashbin:dance".
"""
import argparse
import csv
import random
from collections import Counter
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

# Dataset class -> bin (matched case-insensitively). Edit for your local rules.
CLASS_TO_BIN = {
    "paper": "recycling",
    "plastic": "recycling",
    "glass": "recycling",
    "metal": "recycling",
    "cardboard": "recycling",
    "biodegradable": "organics",
    "cloth": "landfill",
}
BIN_COLORS = {  # BGR
    "recycling": (255, 120, 0),
    "organics": (0, 160, 0),
    "landfill": (60, 60, 60),
    "none": (120, 120, 120),
}


def to_bin(label: str) -> str:
    return CLASS_TO_BIN.get(label.lower(), "landfill")


def choose_bin(result, threshold: float, margin: float = 0.0):
    """Return (bin, label, conf, box_index).

    Unsure items go to landfill: one wrong item in the blue bin can spoil a
    whole load, while one recyclable in landfill costs very little. Unsure
    means the best guess is under `threshold`, or a second guess for a
    different bin is within `margin` of it (the model can't decide)."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return "none", None, 0.0, None
    i = int(boxes.conf.argmax())
    label = result.names[int(boxes.cls[i])]
    conf = float(boxes.conf[i])
    if conf < threshold:
        return "landfill", label, conf, i
    bin_name = to_bin(label)
    for j in range(len(boxes)):
        if j == i:
            continue
        other = result.names[int(boxes.cls[j])]
        if to_bin(other) != bin_name and conf - float(boxes.conf[j]) < margin:
            return "landfill", label, conf, i
    return bin_name, label, conf, i


def yolo_line(cls_id: int, xywhn) -> str:
    x, y, w, h = (float(v) for v in xywhn)
    return f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


class Collector:
    """Saves confirmed/corrected samples in YOLO format plus a decisions log."""

    def __init__(self, root: Path):
        self.images = root / "images"
        self.labels = root / "labels"
        self.unlabeled = root / "unlabeled"
        for d in (self.images, self.labels, self.unlabeled):
            d.mkdir(parents=True, exist_ok=True)
        self.csv = root / "decisions.csv"
        if not self.csv.exists():
            self.csv.write_text("time,predicted,confidence,bin,correct,true_label,saved_as\n")

    def save(self, frame, label_lines, stem: str) -> str:
        if label_lines:
            cv2.imwrite(str(self.images / f"{stem}.jpg"), frame)
            (self.labels / f"{stem}.txt").write_text("\n".join(label_lines) + "\n")
            return "labeled"
        cv2.imwrite(str(self.unlabeled / f"{stem}.jpg"), frame)
        return "unlabeled"

    def log(self, row: list) -> None:
        with self.csv.open("a", newline="") as f:
            csv.writer(f).writerow(row)


def ask_feedback(names: dict, predicted: str | None, bin_name: str):
    """Ask in the terminal. Returns (correct: bool|None, true_label: str|None).

    names maps class id -> name and may include extra classes the model
    doesn't know yet (e.g. LANDFILL), so new classes can be collected too."""
    shown = f"{predicted} -> {bin_name.upper()}" if predicted else "nothing detected"
    ans = input(f"Model said: {shown}. Correct? [y]es / [n]o / [s]kip: ").strip().lower()
    if ans.startswith("y"):
        return True, predicted
    if not ans.startswith("n"):
        return None, None
    options = list(names.values())
    for k, name in enumerate(options, 1):
        print(f"  {k}. {name} ({to_bin(name)})")
    print("  0. none of these")
    pick = input("What was it really? number: ").strip()
    if pick.isdigit() and 1 <= int(pick) <= len(options):
        return False, options[int(pick) - 1]
    return False, None


class SortController:
    """Auto mode: sort only after the model has agreed with itself for a while.

        idle      nothing detected, do nothing
        checking  a box appeared: collect a guess from every frame for `hold`
                  seconds, so one odd frame (a hallucination) can't trigger
        sorting   decided: the caller tips the plate
        cooldown  wait `cooldown` seconds, then back to idle

    The decision is the bin most frames voted for. If the box was missing in
    too many frames it was probably a hallucination, so nothing happens. If
    the frames disagree too much, the item goes to landfill."""

    GONE_S = 1.0   # no box for this long while checking = the item left

    def __init__(self, hold: float = 3.0, cooldown: float = 5.0,
                 presence: float = 0.7, agree: float = 0.6):
        self.hold, self.cooldown = hold, cooldown
        self.presence, self.agree = presence, agree
        self.state = "idle"
        self.start = self.until = self.last_seen = 0.0
        self.votes = []

    def status(self, now: float) -> str:
        if self.state == "checking":
            return f"checking {now - self.start:.1f}/{self.hold:.0f}s"
        if self.state == "cooldown":
            return f"cooldown {max(0.0, self.until - now):.0f}s"
        return self.state

    def update(self, now: float, bin_name: str, label, conf: float):
        """Feed one frame's best guess. Returns (bin, label, conf) once a
        decision is made, else None."""
        seen = label is not None
        if self.state == "cooldown":
            if now < self.until:
                return None
            self.state = "idle"
        if self.state == "sorting":
            return None
        if self.state == "idle":
            if not seen:
                return None
            self.state, self.start, self.votes = "checking", now, []
        if seen:
            self.last_seen = now
            self.votes.append((bin_name, label, conf))
        else:
            self.votes.append(None)
            if now - self.last_seen > self.GONE_S:
                self.state = "idle"      # the item went away before we decided
                return None
        if now - self.start < self.hold:
            return None
        return self._decide()

    def _decide(self):
        hits = [v for v in self.votes if v]
        if len(hits) < self.presence * len(self.votes):
            print(f"ignored: a box in only {len(hits)}/{len(self.votes)} frames")
            self.state = "idle"
            return None
        bin_name, n = Counter(b for b, _, _ in hits).most_common(1)[0]
        in_bin = [(lab, c) for b, lab, c in hits if b == bin_name]
        label = Counter(lab for lab, _ in in_bin).most_common(1)[0][0]
        conf = sum(c for _, c in in_bin) / len(in_bin)
        if n < self.agree * len(hits):
            print(f"unsure: {bin_name} in only {n}/{len(hits)} frames -> landfill")
            bin_name = "landfill"
        self.state = "sorting"
        return bin_name, label, conf

    def sorted_item(self, now: float) -> None:
        self.state, self.until = "cooldown", now + self.cooldown


class PlateWatcher:
    """Detects an item landing by comparing frames to an empty-plate photo."""

    SIZE = (160, 120)       # compare small, blurred images: fast and noise-tolerant
    PIXEL_DIFF = 25         # grey-level change that counts as "different"
    MOTION = 0.005          # changed fraction between frames that counts as moving

    def __init__(self, change: float, stable_frames: int):
        self.change, self.stable_frames = change, stable_frames
        self.reference = None
        self.empty = None               # the startup photo of the truly empty plate
        self.prev = None
        self.still = 0
        self.state = "ready"            # ready -> (sort) -> settling -> ready

    def _prep(self, frame):
        g = cv2.cvtColor(cv2.resize(frame, self.SIZE), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0)

    def _frac(self, a, b) -> float:
        return float((cv2.absdiff(a, b) > self.PIXEL_DIFF).mean())

    def set_reference(self, frame) -> None:
        self.reference = self._prep(frame).astype("float32")
        if self.empty is None:
            self.empty = self.reference.copy()

    def update(self, frame) -> bool:
        """Feed one frame. Returns True once when a settled item should be sorted."""
        g = self._prep(frame)
        if self.reference is None:
            self.set_reference(frame)
        ref = cv2.convertScaleAbs(self.reference)
        occupied = self._frac(g, ref) > self.change
        moving = self.prev is not None and self._frac(g, self.prev) > self.MOTION
        self.prev = g

        if self.state == "settling":
            # after a sort (or a false alarm) wait for the scene to stop moving,
            # then take whatever is there now as the new "empty" picture, so a
            # stuck item or a lighting change can't jam it like before
            self.still = 0 if moving else self.still + 1
            if self.still >= 2 * self.stable_frames:
                self.set_reference(frame)
                self.state, self.still = "ready", 0
            return False
        if not occupied:
            # slowly follow lighting changes while the plate is empty
            cv2.accumulateWeighted(g.astype("float32"), self.reference, 0.05)
            self.still = 0
            self.state = "ready"
            return False
        if self.state != "ready":
            return False
        if self._frac(g, cv2.convertScaleAbs(self.empty)) <= self.change:
            # back to the empty plate we started with (e.g. a stuck item fell
            # off after a sort): nothing new arrived, so don't sort
            self.reference = self.empty.copy()
            return False
        self.still = 0 if moving else self.still + 1
        return self.still >= self.stable_frames

    def item_box(self, frame):
        """Normalised (x, y, w, h) box around whatever differs from the empty
        plate, or None. Lets us label items the model couldn't box."""
        if self.reference is None:
            return None
        g = self._prep(frame)
        mask = (cv2.absdiff(g, cv2.convertScaleAbs(self.reference)) > self.PIXEL_DIFF)
        mask = cv2.morphologyEx(mask.astype("uint8") * 255, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        W, H = self.SIZE
        if w * h < 0.005 * W * H:
            return None
        return ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H)

    def sorted_item(self) -> None:
        self.state, self.still = "settling", 0


def dance(plate, screen, why: str) -> None:
    print(f"dance! ({why})")
    if screen:
        screen.show("\x00\x01 Dance time!", "\x02\x03")
    plate.dance()


def item_box(args, frame, result, idx):
    """Where the item is: the area that changed since the plate was empty if we
    track that (it doesn't depend on the model being right), else the model's box."""
    watcher = getattr(args, "watcher", None)
    box = watcher.item_box(frame) if watcher else None
    if box is None and idx is not None:
        box = result.boxes.xywhn[idx]
    return box


DAD_UNSURE = [
    "son: dad... I don't know what this is. dad: {d}. It's okay not to know, son. That's why I'm here.",
    "son: I froze up, dad. dad: {d}. Hey. Look at me. We all freeze sometimes.",
    "son: I'm sorry, I can't tell. dad: {d}. Never apologize for asking, kiddo.",
    "son: ...help? dad: {d}. I'll always help you. Always.",
]
DAD_PROUD = [
    "son: {s} ({l}). dad: {d}. That's my boy. *wipes a single tear*",
    "son: {s} ({l})? dad: {d}. You did it all by yourself. I'm so proud of you.",
    "son: {s} ({l}). dad: {d}. Your mother would've loved to see this.",
    "son: {s} ({l}). dad: {d}. ...You're growing up too fast, son.",
    "son: {s} ({l}). dad: {d}. I remember when you couldn't tell a cup from a banana.",
]
DAD_WRONG = [
    "son: {s} ({l}). dad: no son, {d}. See son, that's how you do it.",
    "son: {s} ({l}). dad: {d}, son. It's alright. I made that mistake too, once.",
    "son: {s} ({l}). dad: no... {d}. I'm not mad. I'm just disappointed.",
    "son: {s} ({l}). dad: {d}. Hey, chin up. Failure is just learning in disguise.",
    "son: {s} ({l}). dad: {d}. Go to your room. ...No wait, come back, I'm sorry.",
]


def dad_says(label, son_bin, dad_bin) -> None:
    s, d = (son_bin or "").upper(), dad_bin.upper()
    if not label:
        lines = DAD_UNSURE
    elif son_bin == dad_bin:
        lines = DAD_PROUD
    else:
        lines = DAD_WRONG
    print(random.choice(lines).format(s=s, d=d, l=label))


def ask_cloud(args, frame, result, idx, local_bin, detail, screen):
    """Let the cloud model pick the bin for the item the local model found.

    The local model only decides *that* something is there; the cloud always
    makes the final call. If the cloud can't be reached (after one retry) the
    item goes to landfill, unless --offline local says to trust the local
    model instead."""
    if screen:
        screen.show("Thinking...", "asking cloud")
    box = item_box(args, frame, result, idx)
    t0 = time.time()
    crop = args.cloud_client.crop(frame, box, pad=0.6)
    # what the cloud saw, to check when it gets something wrong
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(args.log_dir) / "last_cloud.jpg"), crop)
    answer = args.cloud_client.classify(crop, args.class_names, whole=frame)
    if answer is None:
        answer = args.cloud_client.classify(crop, args.class_names, whole=frame)   # one retry
    if answer is None:
        if args.offline == "local":
            return local_bin, detail + " | cloud failed, local answer", "offline guess", None
        return "landfill", detail + " | cloud failed -> landfill", "no internet", None
    if answer["item_prob"] < 0.3:
        return "none", f"cloud: plate looks empty ({answer['item_prob']:.0%} item), not sorting", "", answer
    cloud_bin, cloud_conf = answer["bin"], answer["bin_conf"]
    from cloud_classifier import OBJECTS
    obj, obj_conf = answer.get("object"), answer.get("object_conf", 0.0)
    if obj:
        print(f"cloud thinks it's: {obj} ({obj_conf:.0%})")
    if obj and OBJECTS.get(obj) and obj_conf >= args.cloud_threshold:
        # the cloud knows what it is: the bin comes from our table
        cloud_bin, cloud_conf = OBJECTS[obj], obj_conf
        answer["bin"], answer["bin_conf"] = cloud_bin, cloud_conf
    took = time.time() - t0
    lcd_line = f"cloud {cloud_conf:.0%}"
    if cloud_conf < args.cloud_threshold:
        print(f"cloud unsure: {cloud_bin} {cloud_conf:.0%} -> landfill")
        cloud_bin, lcd_line = "landfill", "unsure"
    agree = "agrees" if cloud_bin == local_bin else f"overrode {local_bin}"
    if obj:
        agree += f", {obj}"
    if answer["material"]:
        agree += f", {answer['material']} {answer['material_conf']:.0%}"
    return cloud_bin, f"cloud {cloud_conf:.0%} ({agree}, {took:.1f}s)", lcd_line, answer


def log_sort(args, frame, result, idx, name_to_id, local, answer, final_bin) -> None:
    """Save the photo of an item about to be sorted, as training data if possible.

    It only becomes a label when the cloud is sure of the material AND that
    material belongs in the bin the cloud picked; a wrong label teaches the
    model the wrong thing, so anything doubtful goes to unlabeled/ instead."""
    lines = []
    material = answer["material"] if answer else None
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if final_bin == "none":
        if answer["item_prob"] <= 0.05:
            # a false alarm on an empty plate: save it as a background image
            # (empty label file), which teaches the model there's nothing there
            cv2.imwrite(str(args.photo_log.images / f"{stem}.jpg"), frame)
            (args.photo_log.labels / f"{stem}.txt").write_text("")
            saved, material = "background", None
        else:
            saved = args.photo_log.save(frame, [], stem)
        write_sort_row(args, stem, local, answer, None, final_bin, saved)
        print(f"photo saved ({saved})")
        return
    if (material in name_to_id and item_box(args, frame, result, idx) is not None
            and answer["material_conf"] >= args.cloud_threshold
            and answer["bin_conf"] >= args.cloud_threshold
            and to_bin(material) == answer["bin"]):
        lines.append(yolo_line(name_to_id[material], item_box(args, frame, result, idx)))
    saved = args.photo_log.save(frame, lines, stem)
    write_sort_row(args, stem, local, answer, material, final_bin, saved)
    print(f"photo saved ({saved}{': ' + material if lines else ''})")


def write_sort_row(args, stem, local, answer, material, final_bin, saved) -> None:
    label, conf, local_bin = local
    row = [stem, label or "", f"{conf:.3f}", local_bin,
           answer["bin"] if answer else "", f"{answer['bin_conf']:.3f}" if answer else "",
           material or "", f"{answer['material_conf']:.3f}" if material else "",
           final_bin, saved, f"{stem}.jpg"]
    with (Path(args.log_dir) / "sorts.csv").open("a", newline="") as f:
        csv.writer(f).writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="trained weights, e.g. best.pt")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    # 1280x720 uses the webcam's full 16:9 sensor; 640x480 crops the middle,
    # which looks zoomed in. The model resizes to --imgsz anyway.
    ap.add_argument("--width", type=int, default=1280, help="camera capture width")
    ap.add_argument("--height", type=int, default=720, help="camera capture height")
    ap.add_argument("--threshold", type=float, default=0.50,
                    help="minimum confidence to sort out of landfill")
    ap.add_argument("--margin", type=float, default=0.15,
                    help="landfill it if a guess for another bin is this close to the best one")
    ap.add_argument("--min-conf", type=float, default=0.25,
                    help="minimum confidence to draw a box")
    ap.add_argument("--trigger-conf", type=float, default=0.4,
                    help="(auto mode) boxes weaker than this don't count as an item "
                         "being there, so faint false boxes can't start a sort")
    ap.add_argument("--imgsz", type=int, default=640, help="model input size")
    ap.add_argument("--extra-classes", default="LANDFILL",
                    help="comma-separated new classes you can label that the model "
                         "doesn't know yet (they go to landfill unless added to CLASS_TO_BIN)")
    ap.add_argument("--log-dir", default="collected", help="where to save data")
    ap.add_argument("--no-feedback", action="store_true",
                    help="don't ask or save anything, just sort")
    ap.add_argument("--servo", action="store_true",
                    help="tilt the plate into the chosen bin (needs the PCA9685 and hardware/calibrate.py)")
    ap.add_argument("--tilt", type=float, default=None,
                    help="tray tilt in degrees when dumping (default 65, or what calibrate.py steep found)")
    ap.add_argument("--auto", action="store_true",
                    help="sort automatically when an item settles on the plate")
    ap.add_argument("--trigger", choices=["detect", "motion", "hybrid"], default=None,
                    help="auto mode: 'detect' waits for the model to agree with itself "
                         "for --hold seconds; 'motion' compares to an empty-plate photo, "
                         "so it reacts to anything, even items the model can't see "
                         "(best with --cloud); 'hybrid' sorts on whichever fires "
                         "first. Default: hybrid with --cloud, else detect")
    ap.add_argument("--hold", type=float, default=3.0,
                    help="auto mode (detect): seconds of steady guesses before sorting")
    ap.add_argument("--cooldown", type=float, default=5.0,
                    help="auto mode (detect): seconds to wait after a sort")
    ap.add_argument("--change", type=float, default=0.02,
                    help="auto mode: fraction of the image that must change to count as an item")
    ap.add_argument("--stable-frames", type=int, default=3,
                    help="auto mode: still frames in a row before sorting")
    ap.add_argument("--lcd", nargs="?", const="gpio", metavar="KIND",
                    help='show results on the LCD: "gpio" (default, wired to the Pi) '
                         'or an I2C backpack address like 0x27')
    ap.add_argument("--view-width", type=int, default=800,
                    help="width of the camera window in pixels")
    ap.add_argument("--cloud", action="store_true",
                    help="ask a cloud vision model which bin each item goes in "
                         "(needs OPENAI_API_KEY; falls back to the local model if it fails)")
    ap.add_argument("--offline", choices=["landfill", "local"], default="landfill",
                    help="with --cloud, what to do if the cloud can't be reached: "
                         "landfill (default) or use the local model's guess")
    ap.add_argument("--independent", action="store_true",
                    help="with --cloud, let the local model sort item types it has "
                         "matched the cloud on (30+ sorts, 95%%+) without asking; "
                         "see vision/report_card.py")
    ap.add_argument("--cloud-timeout", type=float, default=12,
                    help="seconds to wait for each cloud answer")
    ap.add_argument("--cloud-threshold", type=float, default=0.5,
                    help="cloud answers less sure than this go to landfill")
    ap.add_argument("--no-photo-log", action="store_true",
                    help="(auto mode) don't save a photo of every sorted item")
    ap.add_argument("--no-fun", action="store_true",
                    help="(auto mode) no idle facts, dances or QR easter egg")
    ap.add_argument("--idle-dance", type=float, default=270,
                    help="(auto mode) dance after this many idle seconds (0 = never)")
    ap.add_argument("--headless", action="store_true",
                    help="no camera window, for running without a monitor; stop with Ctrl+C")
    args = ap.parse_args()

    # without --servo the plate runs in dry-run mode and just prints its moves
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hardware"))
    from gimbal import Gimbal
    plate = Gimbal(dry_run=not args.servo, tilt=args.tilt)
    from lcd import Screen
    screen = Screen(args.lcd) if args.lcd else None
    if screen:
        screen.show("Starting...")

    cloud = None
    if args.cloud:
        from cloud_classifier import CloudClassifier
        cloud = CloudClassifier(timeout=args.cloud_timeout)
    args.cloud_client = cloud
    if cloud:
        from report_card import Trust
        args.trust = Trust(Path(args.log_dir) / "sorts.csv")

    model = YOLO(args.model)
    names = model.names
    # new classes get the next ids after the model's own, in the order given
    for extra in filter(None, (c.strip() for c in args.extra_classes.split(","))):
        if extra not in names.values():
            names = {**names, len(names): extra}
    name_to_id = {v: k for k, v in names.items()}
    collector = None if args.no_feedback else Collector(Path(args.log_dir))
    args.class_names = list(names.values())
    if args.trigger is None:
        args.trigger = "hybrid" if args.cloud else "detect"
    args.fun = None
    if args.auto and args.trigger in ("detect", "hybrid") and not args.no_fun:
        from idle_fun import IdleFun
        args.fun = IdleFun(dance_after=args.idle_dance)
    args.photo_log = None
    if args.auto and not args.no_photo_log:
        args.photo_log = Collector(Path(args.log_dir))
        sorts_csv = Path(args.log_dir) / "sorts.csv"
        if not sorts_csv.exists():
            sorts_csv.write_text("time,local_label,local_conf,local_bin,cloud_bin,cloud_conf,"
                                 "cloud_material,material_conf,final_bin,saved_as,file\n")

    cap = cv2.VideoCapture(args.camera)
    # ask for MJPG before the size: most USB webcams only manage a few fps at
    # 720p uncompressed, and on Linux the format must be set first to stick
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    # keep only the newest frame; otherwise slow inference shows frames from
    # seconds ago and the picture looks frozen
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}; try --camera 1")

    ctrl = (SortController(args.hold, args.cooldown)
            if args.auto and args.trigger in ("detect", "hybrid") else None)
    watcher = (PlateWatcher(args.change, args.stable_frames)
               if args.auto and args.trigger in ("motion", "hybrid") else None)
    args.watcher = watcher
    if watcher:
        print("Auto mode: keep the plate EMPTY for a moment while I take a reference.")
        for _ in range(10):        # let the camera's exposure settle
            cap.read()
        ok, frame = cap.read()
        if ok:
            watcher.set_reference(frame)
    if screen:
        screen.idle()
    try:
        run(args, cap, model, names, name_to_id, collector, watcher, ctrl, plate, screen)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        plate.home()
        if screen:
            screen.close()


def run(args, cap, model, names, name_to_id, collector, watcher, ctrl, plate, screen) -> None:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.min_conf,
                               verbose=False)[0]
        fps = 1.0 / max(time.time() - t0, 1e-6)
        bin_name, label, conf, idx = choose_bin(result, args.threshold, args.margin)

        now = time.time()
        trigger = False
        fun = args.fun
        if fun and ctrl.state in ("idle", "checking") and fun.saw_dance_code(frame):
            ctrl.sorted_item(now)   # don't try to sort the QR card itself
            if watcher:
                watcher.sorted_item()
            if now - getattr(fun, "last_qr_dance", 0) > 20:
                fun.last_qr_dance = now
                dance(plate, screen, "QR code")
        else:
            if ctrl:    # the model has seen the same thing for --hold seconds
                seen = label is not None and conf >= args.trigger_conf
                decision = ctrl.update(now, bin_name if seen else "none",
                                       label if seen else None, conf)
                if decision:
                    trigger = True
                    bin_name, label, conf = decision
            if watcher and not trigger:   # something landed and stopped moving
                if watcher.update(frame) and (not ctrl or ctrl.state in ("idle", "checking")):
                    trigger = True
                    if label is None:
                        bin_name = "landfill"   # something the model can't name
            if fun and not trigger:
                quiet = (ctrl.state == "idle" and label is None
                         and (not watcher or watcher.state == "ready"))
                if fun.update_idle(now, quiet):
                    dance(plate, screen, "idle too long")

        detail = f"{label} {conf:.0%}" if label else "no item"
        if ctrl:
            detail += f" | {ctrl.status(now)}"
        if watcher:
            detail += f" | plate {watcher.state}"
        key = 255
        if not args.headless:
            view = result.plot()
            w = view.shape[1]
            cv2.rectangle(view, (0, 0), (w, 70), BIN_COLORS[bin_name], -1)
            cv2.putText(view, bin_name.upper(), (10, 47),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            cv2.putText(view, f"{detail} | {fps:.1f} fps", (w - 400, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            if w > args.view_width:   # shrink to fit the screen
                view = cv2.resize(view, (args.view_width, int(view.shape[0] * args.view_width / w)))
            cv2.imshow("Automatic Sorting Trash Bin", view)
            key = cv2.waitKey(1) & 0xFF
        if screen and not trigger:
            page = args.fun.lcd_page(now) if args.fun and ctrl and ctrl.state == "idle" else None
            if page:
                screen.show(*page)
            elif (ctrl and ctrl.state == "idle") or (watcher and watcher.state == "ready"):
                screen.idle()
            elif ctrl and ctrl.state == "checking":
                screen.show("Checking...", f"{label} {conf:.0%}" if label else "")
        if key == ord("q"):
            break
        if key == ord("r") and watcher:
            watcher.empty = None
            watcher.set_reference(frame)
            print("reference updated")
            continue
        if key != ord(" ") and not trigger:
            continue
        if watcher:
            watcher.sorted_item()

        local = (label, conf, bin_name)
        answer = None
        if args.cloud_client and bin_name != "none":
            if args.independent and label and args.trust.trusted(label, conf, args.threshold):
                # the student has earned it for this kind of item: no cloud call
                print(random.choice([
                    "son: {b} ({l}), handled it on my own. dad: *silently nods, eyes glistening*",
                    "son: {b} ({l}), I didn't even need you, dad. dad: ...that's all I ever wanted.",
                    "son: {b} ({l}), all by myself. dad: the student has become the master.",
                ]).format(b=bin_name.upper(), l=label))
                detail += " | sorted alone, no cloud"
                lcd_line = f"{label} {conf:.0%}"
            else:
                son_bin = bin_name
                bin_name, detail, lcd_line, answer = ask_cloud(args, frame, result, idx, bin_name,
                                                               detail, screen)
                if answer and bin_name != "none":
                    args.trust.record(label, son_bin, bin_name)
                    dad_says(label, son_bin, bin_name)
        if args.photo_log and (bin_name != "none" or answer):
            log_sort(args, frame, result, idx, name_to_id, local, answer, bin_name)
        if bin_name == "none" and answer:
            print(detail)
            if screen:
                screen.show("Nothing there?", "not sorting")
        else:
            print(f"SORT -> {bin_name.upper()} ({detail})")
        if bin_name == "none" and answer:
            pass
        elif screen and args.cloud_client:
            screen.show(f"> {bin_name.upper()}", lcd_line)
        elif screen:
            unsure = bool(label) and bin_name == "landfill" and to_bin(label) != "landfill"
            screen.sorting(bin_name, label, conf, unsure)
        if bin_name != "none":
            plate.dump(bin_name)
            if args.fun:
                args.fun.count(bin_name)
        if ctrl:
            ctrl.sorted_item(time.time())   # cooldown starts once the plate is level again
        if collector is None:
            continue

        correct, true_label = ask_feedback(names, label, bin_name)
        if correct is None:
            print("skipped\n")
            continue
        stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        lines = []
        if true_label is not None:
            # box: the model's most confident one, else the region that differs
            # from the empty plate (auto mode); class: your answer
            box = result.boxes.xywhn[idx] if idx is not None else (
                watcher.item_box(frame) if watcher else None)
            if box is not None:
                lines.append(yolo_line(name_to_id[true_label], box))
        saved = collector.save(frame, lines, stem)
        collector.log([datetime.now().isoformat(timespec="seconds"), label or "",
                       f"{conf:.3f}", bin_name, correct, true_label or "", saved])
        print(f"saved ({saved})\n")


if __name__ == "__main__":
    main()
