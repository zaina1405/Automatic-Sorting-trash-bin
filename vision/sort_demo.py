"""Sort with your trained model and collect new training data as you go.

Runs a YOLO detector you trained (for example on the GARBAGE CLASSIFICATION 3
dataset), shows boxes and the chosen bin, and lets you confirm or correct each
decision. Every confirmed or corrected item is saved as a ready-to-train
image + YOLO label, so the bin builds its own dataset from real use.

    python vision/sort_demo.py --model best.pt
    python vision/sort_demo.py --model best.pt --no-feedback   # just sort
    python vision/sort_demo.py --model best.pt --auto          # hands-free
    python vision/sort_demo.py --model best.pt --auto --servo  # and move the gimbal
    python vision/sort_demo.py --model best.pt --auto --servo --no-feedback \
        --lcd --headless                                       # no monitor needed

Keys in the camera window:
    SPACE  sort the current item now, then answer in the terminal
    q      quit

    r      (auto mode) retake the empty-tray photo

Auto mode (--auto) compares the tray to a photo of it empty. When something is
on it and has been still for 0.5 s, the model looks at every frame until the
same bin wins 5 frames in a row at 70% or more. Anything suspicious goes to
landfill: no agreement within 3 s, or more than one item. After each dump it
checks that the tray is empty, retries once with a shake, and if the item is
still there it stops and raises the alarm until someone clears the tray.
The numbers are in hardware/bin_config.py; the logic is in vision/decision.py.

Saved under --log-dir (default: collected/):
    images/*.jpg, labels/*.txt   YOLO-format training data
    unlabeled/*.jpg              misses with no usable box: label these by hand
    decisions.csv                every decision, for measuring real accuracy

In auto mode, every sort also saves the photo taken just before the tray
moves (turn off with --no-photo-log). With --cloud, the cloud model names the
item's material too: when it is sure and agrees with its own bin choice, the
photo is saved to images/ + labels/ with the local model's box and the cloud's
class, ready for training/retrain.py. Everything else goes to unlabeled/.
Each sort is logged in sorts.csv.

Easter eggs in auto mode (vision/idle_fun.py, turn off with --no-fun): while
idle the LCD alternates the smiley with recycling facts and a sort counter,
the tray dances once after --idle-dance seconds (270) of nothing, and it
dances whenever the camera sees a QR code that says "trashbin:dance".
"""
import argparse
import csv
import random
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hardware"))
import bin_config as cfg
from decision import Guess, SortLoop, TrayWatch, count_items
from gimbal import Gimbal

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
    """Return (bin, label, conf, box_index) for the model's best guess.

    Under `threshold` it goes to landfill: one wrong item in the blue bin can
    spoil a whole load, while one recyclable in landfill costs very little."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return "none", None, 0.0, None
    i = int(boxes.conf.argmax())
    label = result.names[int(boxes.cls[i])]
    conf = float(boxes.conf[i])
    return (to_bin(label) if conf >= threshold else "landfill"), label, conf, i


def tray_only(result):
    """Drop boxes centred outside the tray, like a bin or a person behind it."""
    x, y, w, h = cfg.TRAY_ROI
    if result.boxes is None or (x, y, w, h) == (0, 0, 1, 1):
        return result
    c = result.boxes.xywhn
    return result[(c[:, 0] >= x) & (c[:, 0] <= x + w) & (c[:, 1] >= y) & (c[:, 1] <= y + h)]


def look(result) -> Guess:
    """One frame's guess, for SortLoop."""
    _, label, conf, _ = choose_bin(result, 0.0)
    if label is None:
        return Guess()
    sure = [b for b, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
            if c >= cfg.MULTI_CONF]
    return Guess(to_bin(label), label, conf, count_items(sure))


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


class Alarm:
    """Blinks an LED or beeps an active buzzer, if ALARM_PIN is set."""

    def __init__(self):
        self.out = None
        if cfg.ALARM_PIN is not None:
            from gpiozero import LED
            self.out = LED(cfg.ALARM_PIN)

    def on(self) -> None:
        if self.out:
            self.out.blink(0.3, 0.3)

    def off(self) -> None:
        if self.out:
            self.out.off()


def report_stuck(args, screen, alarm, bin_name: str) -> None:
    print(f"ERROR: something is stuck on the tray after two tries ({bin_name}). "
          "Clear it by hand and I'll carry on.")
    with (Path(args.log_dir) / "errors.csv").open("a", newline="") as f:
        csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),
                                "stuck item", bin_name])
    if screen:
        screen.show("STUCK! Please", "clear the tray")
    alarm.on()


def dance(gimbal, screen, why: str) -> None:
    print(f"dance! ({why})")
    if screen:
        screen.show("\x00\x01 Dance time!", "\x02\x03")
    gimbal.dance()


def item_box(args, frame, result, idx):
    """Where the item is: the area that changed since the tray was empty if we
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
        return "none", f"cloud: tray looks empty ({answer['item_prob']:.0%} item), not sorting", "", answer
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
            # a false alarm on an empty tray: save it as a background image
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
    ap.add_argument("--threshold", type=float, default=cfg.CONFIDENCE,
                    help="minimum confidence to sort out of landfill")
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
                    help="move the gimbal (needs the PCA9685 and calibration)")
    ap.add_argument("--tilt", type=float, default=None,
                    help="dump angle to try instead of the one in bin_config.py")
    ap.add_argument("--auto", action="store_true",
                    help="sort automatically when an item settles on the tray")
    ap.add_argument("--change", type=float, default=cfg.CHANGE,
                    help="auto mode: fraction of the tray that must change to count as an item")
    ap.add_argument("--new-reference", action="store_true",
                    help="auto mode: retake the empty-tray photo at startup (tray must be empty)")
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

    # without --servo the gimbal only prints its moves
    gimbal = Gimbal(dry_run=not args.servo, tilt=args.tilt)
    args.weight = None
    if cfg.WEIGHT_CHECK and args.servo:
        from weight import WeightCheck
        if "baseline_ma" not in gimbal.cal:
            raise SystemExit("weigh the empty tray first: python hardware/calibrate.py baseline")
        args.weight = WeightCheck(gimbal)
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
    args.fun = None
    if args.auto and not args.no_fun:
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

    watcher = loop = None
    if args.auto:
        watcher, loop = TrayWatch(args.change), SortLoop(args.threshold)
        load_reference(cap, watcher, args.new_reference)
    args.watcher = watcher
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    # systemd stops us with SIGTERM: treat it like Ctrl+C so the tray goes home
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if screen:
        screen.idle()
    try:
        run(args, cap, model, names, name_to_id, collector, watcher, loop, gimbal, screen)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        gimbal.home()
        if screen:
            screen.close()


def read_fresh(cap):
    """Skip frames the camera buffered while we were busy, then read one."""
    for _ in range(5):
        cap.grab()
    return cap.read()


def load_reference(cap, watcher, retake: bool) -> None:
    """Use the stored empty-tray photo, or take it now if there isn't one."""
    for _ in range(10):        # let the camera's exposure settle
        cap.read()
    photo = None if retake else cv2.imread(str(cfg.EMPTY_TRAY_PHOTO))
    if photo is None:
        ok, photo = cap.read()
        if not ok:
            raise SystemExit("no picture from the camera")
        cv2.imwrite(str(cfg.EMPTY_TRAY_PHOTO), photo)
        print(f"took a new empty-tray photo: {cfg.EMPTY_TRAY_PHOTO} (check that it IS empty)")
    watcher.set_reference(photo)


def dump(args, gimbal, watcher, loop, cap, bin_name: str, shake: bool = False) -> None:
    gimbal.dump(bin_name, shake=shake)
    if loop:
        watcher.reset()
        if gimbal.dry_run:
            loop.wait_for_empty()   # nothing moved: wait for you to take the item off
        else:
            loop.dumped()           # next: check that the tray really is empty
        read_fresh(cap)


def run(args, cap, model, names, name_to_id, collector, watcher, loop, gimbal, screen) -> None:
    alarm = Alarm()
    fun = args.fun
    last_bin, waiting_since, last_qr_dance = "landfill", time.time(), 0.0

    def predict(frame):
        return tray_only(model.predict(frame, imgsz=args.imgsz, conf=args.min_conf,
                                       verbose=False)[0])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = t0 = time.time()
        # in auto mode the model only runs once an item has settled
        result = predict(frame) if not loop or loop.state == "judging" else None
        fps = 1.0 / max(time.time() - t0, 1e-6)
        bin_name, label, conf, idx = (
            choose_bin(result, args.threshold) if result is not None else ("none", None, 0.0, None))
        decision = None
        if loop:
            watcher.update(now, frame)
            if (fun and loop.state in ("ready", "settling", "judging")
                    and fun.saw_dance_code(frame)):
                if now - last_qr_dance > 20:
                    last_qr_dance = now
                    dance(gimbal, screen, "QR code")
                watcher.reset()
                loop.wait_for_empty()       # don't sort the QR card itself
                continue
            event = loop.update(now, watcher.occupied, watcher.still_for,
                                look(result) if result is not None else None)
            if event == "retry":
                print(f"still on the tray: trying {last_bin} again with a shake")
                dump(args, gimbal, watcher, loop, cap, last_bin, shake=True)
                continue
            if event == "fault":
                report_stuck(args, screen, alarm, last_bin)
            elif event == "cleared":
                print("tray is clear again, carrying on")
                alarm.off()
            elif event:
                decision = event
                bin_name, label, conf = decision.bin, decision.label, decision.conf
            if loop.state == "ready" and not watcher.occupied:
                watcher.follow_light()
            if loop.state != "waiting":
                waiting_since = now
            elif now - waiting_since > 5:
                waiting_since = now
                print("The tray doesn't match the empty-tray photo. Clear it, or if it IS empty "
                      "(new lighting, camera moved) press r or restart with --new-reference.")
                if screen:
                    screen.show("Tray not empty?", "clear it or r")
            idle = loop.state in ("ready", "waiting")
            if fun and fun.update_idle(now, idle) and loop.state == "ready":
                dance(gimbal, screen, "idle too long")
                watcher.reset()
                loop.wait_for_empty()
                continue

        detail = f"{label} {conf:.0%}" if label else "no item"
        if loop and not decision:
            detail += f" | {loop.state}"
        key = 255
        if not args.headless:
            view = result.plot() if result is not None else frame.copy()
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
        if screen and loop and not decision:
            page = fun.lcd_page(now) if fun and loop.state == "ready" else None
            if page:
                screen.show(*page)
            elif loop.state == "ready":
                screen.idle()
            elif loop.state == "judging":
                screen.show("Checking...", f"{label} {conf:.0%}" if label else "")
        if key == ord("q"):
            break
        if key == ord("r") and loop:
            cv2.imwrite(str(cfg.EMPTY_TRAY_PHOTO), frame)
            watcher.set_reference(frame)
            watcher.reset()
            loop.wait_for_empty()
            alarm.off()
            print("empty-tray photo retaken")
            continue
        if not decision:
            if key != ord(" ") or (loop and loop.state == "fault"):
                continue
            if result is None:      # SPACE in auto mode, before the item settled
                result = predict(frame)
                bin_name, label, conf, idx = choose_bin(result, args.threshold)
            if loop:
                loop.retried = False
        elif decision.why != "agreed":
            detail += f" | {decision.why}"

        local = (label, conf, bin_name)
        answer = None
        lcd_line = ""
        why = decision.why if decision else "agreed"
        # several items at once always go to landfill, so there's nothing to ask
        ask = args.cloud_client and why != "several" and (why == "agreed" or cfg.ASK_CLOUD_IF_UNSURE)
        if ask and (bin_name != "none" or decision):
            if (args.independent and why == "agreed" and label
                    and args.trust.trusted(label, conf, args.threshold)):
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
        if args.weight and bin_name in ("recycling", "organics"):
            material = answer["material"] if answer and answer["material"] else label
            if args.weight.suspicious(material):
                bin_name, lcd_line = "landfill", "weight is off"
                detail += " | weight doesn't match -> landfill"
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
            last_bin = bin_name
            dump(args, gimbal, watcher, loop, cap, bin_name)
            if fun:
                fun.count(bin_name)
        elif loop and answer:
            # the cloud says nothing is there (a shadow, new light): treat what
            # the camera sees now as the empty tray. The stored photo stays.
            watcher.set_reference(frame)
            watcher.reset()
            loop.wait_for_empty()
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
            # from the empty tray (auto mode); class: your answer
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
