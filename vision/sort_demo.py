"""Sort with your trained model and collect new training data as you go.

Runs a YOLO detector you trained (for example on the GARBAGE CLASSIFICATION 3
dataset), shows boxes and the chosen bin, and lets you confirm or correct each
decision. Every confirmed or corrected item is saved as a ready-to-train
image + YOLO label, so the bin builds its own dataset from real use.

    python vision/sort_demo.py --model best.pt
    python vision/sort_demo.py --model best.pt --no-feedback   # just sort
    python vision/sort_demo.py --model best.pt --auto          # hands-free

Keys in the camera window:
    SPACE  sort the current item now, then answer in the terminal
    q      quit

Auto mode: the bin idles until an item appears and stays put with the same
label for --stable-frames frames in a row, sorts it once, then waits until
the plate looks empty before it is ready for the next item. Vision alone
can't see items the model doesn't recognise at all; a load cell under the
plate is the more reliable trigger once the hardware is built.

Saved under --log-dir (default: collected/):
    images/*.jpg, labels/*.txt   YOLO-format training data
    unlabeled/*.jpg              misses with no usable box: label these by hand
    decisions.csv                every decision, for measuring real accuracy
"""
import argparse
import csv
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


def choose_bin(result, threshold: float):
    """Return (bin, label, conf, box_index). Unsure items go to landfill."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return "none", None, 0.0, None
    i = int(boxes.conf.argmax())
    label = result.names[int(boxes.cls[i])]
    conf = float(boxes.conf[i])
    if conf < threshold:
        return "landfill", label, conf, i
    return to_bin(label), label, conf, i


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
    """Ask in the terminal. Returns (correct: bool|None, true_label: str|None)."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="trained weights, e.g. best.pt")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--width", type=int, default=640, help="camera capture width")
    ap.add_argument("--height", type=int, default=480, help="camera capture height")
    ap.add_argument("--threshold", type=float, default=0.50,
                    help="minimum confidence to sort out of landfill")
    ap.add_argument("--min-conf", type=float, default=0.25,
                    help="minimum confidence to draw a box")
    ap.add_argument("--imgsz", type=int, default=640, help="model input size")
    ap.add_argument("--log-dir", default="collected", help="where to save data")
    ap.add_argument("--no-feedback", action="store_true",
                    help="don't ask or save anything, just sort")
    ap.add_argument("--auto", action="store_true",
                    help="sort automatically when an item settles on the plate")
    ap.add_argument("--stable-frames", type=int, default=4,
                    help="auto mode: frames in a row with the same item before sorting")
    ap.add_argument("--empty-frames", type=int, default=4,
                    help="auto mode: empty frames in a row before the next item")
    args = ap.parse_args()

    model = YOLO(args.model)
    names = model.names
    name_to_id = {v: k for k, v in names.items()}
    collector = None if args.no_feedback else Collector(Path(args.log_dir))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}; try --camera 1")

    state, stable, empty, last_label = "ready", 0, 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.min_conf,
                               verbose=False)[0]
        fps = 1.0 / max(time.time() - t0, 1e-6)
        bin_name, label, conf, idx = choose_bin(result, args.threshold)

        trigger = False
        if args.auto:
            if state == "ready":
                stable = stable + 1 if label is not None and label == last_label else (1 if label else 0)
                trigger = stable >= args.stable_frames
            else:  # "wait_empty": just sorted, wait for the plate to clear
                empty = empty + 1 if label is None else 0
                if empty >= args.empty_frames:
                    state, empty, stable = "ready", 0, 0
            last_label = label

        view = result.plot()
        w = view.shape[1]
        detail = f"{label} {conf:.0%}" if label else "no item"
        if args.auto:
            detail += " | ready" if state == "ready" else " | clearing"
        cv2.rectangle(view, (0, 0), (w, 70), BIN_COLORS[bin_name], -1)
        cv2.putText(view, bin_name.upper(), (10, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(view, f"{detail} | {fps:.1f} fps", (w - 400, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Automatic Sorting Trash Bin", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key != ord(" ") and not trigger:
            continue
        state, stable = "wait_empty", 0

        print(f"SORT -> {bin_name.upper()} ({detail})")
        # (servo control goes here once the plate is built)
        if collector is None:
            continue

        correct, true_label = ask_feedback(names, label, bin_name)
        if correct is None:
            print("skipped\n")
            continue
        stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        lines = []
        if true_label is not None and idx is not None:
            # reuse the model's box for the most confident item, with the true class
            lines.append(yolo_line(name_to_id[true_label], result.boxes.xywhn[idx]))
        saved = collector.save(frame, lines, stem)
        collector.log([datetime.now().isoformat(timespec="seconds"), label or "",
                       f"{conf:.3f}", bin_name, correct, true_label or "", saved])
        print(f"saved ({saved})\n")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
