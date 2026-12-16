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

Auto mode uses background subtraction, so it needs no extra sensor: with the
plate empty at startup it saves a reference image, then triggers when enough
of the picture differs from that reference and has stopped moving. That
catches any item, even one the model doesn't recognise (which goes to
landfill). After sorting it waits for the plate to look empty again.
Keep the camera pointed at the plate with steady lighting.

Saved under --log-dir (default: collected/):
    images/*.jpg, labels/*.txt   YOLO-format training data
    unlabeled/*.jpg              misses with no usable box: label these by hand
    decisions.csv                every decision, for measuring real accuracy
"""
import argparse
import csv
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


class PlateWatcher:
    """Detects an item landing by comparing frames to an empty-plate photo."""

    SIZE = (160, 120)       # compare small, blurred images: fast and noise-tolerant
    PIXEL_DIFF = 25         # grey-level change that counts as "different"
    MOTION = 0.005          # changed fraction between frames that counts as moving

    def __init__(self, change: float, stable_frames: int):
        self.change, self.stable_frames = change, stable_frames
        self.reference = None
        self.prev = None
        self.still = 0
        self.state = "ready"            # ready -> (sort) -> clearing -> ready

    def _prep(self, frame):
        g = cv2.cvtColor(cv2.resize(frame, self.SIZE), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (5, 5), 0)

    def _frac(self, a, b) -> float:
        return float((cv2.absdiff(a, b) > self.PIXEL_DIFF).mean())

    def set_reference(self, frame) -> None:
        self.reference = self._prep(frame).astype("float32")

    def update(self, frame) -> bool:
        """Feed one frame. Returns True once when a settled item should be sorted."""
        g = self._prep(frame)
        if self.reference is None:
            self.set_reference(frame)
        ref = cv2.convertScaleAbs(self.reference)
        occupied = self._frac(g, ref) > self.change
        moving = self.prev is not None and self._frac(g, self.prev) > self.MOTION
        self.prev = g

        if not occupied:
            # slowly follow lighting changes while the plate is empty
            cv2.accumulateWeighted(g.astype("float32"), self.reference, 0.05)
            self.still = 0
            self.state = "ready"
            return False
        if self.state != "ready":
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
        self.state, self.still = "clearing", 0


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
    ap.add_argument("--imgsz", type=int, default=640, help="model input size")
    ap.add_argument("--extra-classes", default="LANDFILL",
                    help="comma-separated new classes you can label that the model "
                         "doesn't know yet (they go to landfill unless added to CLASS_TO_BIN)")
    ap.add_argument("--log-dir", default="collected", help="where to save data")
    ap.add_argument("--no-feedback", action="store_true",
                    help="don't ask or save anything, just sort")
    ap.add_argument("--servo", action="store_true",
                    help="tilt the plate into the chosen bin (needs the PCA9685)")
    ap.add_argument("--auto", action="store_true",
                    help="sort automatically when an item settles on the plate")
    ap.add_argument("--change", type=float, default=0.02,
                    help="auto mode: fraction of the image that must change to count as an item")
    ap.add_argument("--stable-frames", type=int, default=3,
                    help="auto mode: still frames in a row before sorting")
    ap.add_argument("--lcd", nargs="?", const="gpio", metavar="KIND",
                    help='show results on the LCD: "gpio" (default, wired to the Pi) '
                         'or an I2C backpack address like 0x27')
    ap.add_argument("--view-width", type=int, default=800,
                    help="width of the camera window in pixels")
    ap.add_argument("--headless", action="store_true",
                    help="no camera window, for running without a monitor; stop with Ctrl+C")
    args = ap.parse_args()

    # without --servo the plate runs in dry-run mode and just prints its moves
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hardware"))
    from plate import Plate
    plate = Plate(dry_run=not args.servo)
    from lcd import Screen
    screen = Screen(args.lcd) if args.lcd else None
    if screen:
        screen.show("Starting...")

    model = YOLO(args.model)
    names = model.names
    # new classes get the next ids after the model's own, in the order given
    for extra in filter(None, (c.strip() for c in args.extra_classes.split(","))):
        if extra not in names.values():
            names = {**names, len(names): extra}
    name_to_id = {v: k for k, v in names.items()}
    collector = None if args.no_feedback else Collector(Path(args.log_dir))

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

    watcher = PlateWatcher(args.change, args.stable_frames) if args.auto else None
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
        run(args, cap, model, names, name_to_id, collector, watcher, plate, screen)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        plate.home()
        if screen:
            screen.close()


def run(args, cap, model, names, name_to_id, collector, watcher, plate, screen) -> None:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.min_conf,
                               verbose=False)[0]
        fps = 1.0 / max(time.time() - t0, 1e-6)
        bin_name, label, conf, idx = choose_bin(result, args.threshold, args.margin)

        trigger = watcher.update(frame) if watcher else False
        if trigger and label is None:
            bin_name = "landfill"   # something landed that the model can't name

        detail = f"{label} {conf:.0%}" if label else "no item"
        if watcher:
            detail += f" | {watcher.state}"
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
        if screen and watcher and watcher.state == "ready" and not trigger:
            screen.idle()
        if key == ord("q"):
            break
        if key == ord("r") and watcher:
            watcher.set_reference(frame)
            print("reference updated")
            continue
        if key != ord(" ") and not trigger:
            continue
        if watcher:
            watcher.sorted_item()

        print(f"SORT -> {bin_name.upper()} ({detail})")
        if screen:
            unsure = bool(label) and bin_name == "landfill" and to_bin(label) != "landfill"
            screen.sorting(bin_name, label, conf, unsure)
        if bin_name != "none":
            plate.dump(bin_name)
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
