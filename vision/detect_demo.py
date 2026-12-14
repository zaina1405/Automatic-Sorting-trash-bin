"""Live webcam demo with bounding boxes and no training.

Uses YOLOE, an open-vocabulary detector: you describe the items you want
in plain English (see ITEMS below) and it finds and boxes them. To teach it
a new item, add a phrase to the list for the right bin.

    python vision/detect_demo.py
    python vision/detect_demo.py --model yoloe-26n-seg.pt   # faster, less accurate
    python vision/detect_demo.py --camera 1 --threshold 0.5
    python vision/detect_demo.py --width 1280 --height 720   # wider view on many webcams

Press q to quit.
"""
import argparse
import time

import cv2
from ultralytics import YOLOE

# Item descriptions per bin. Edit these to match your local rules:
# what each bin accepts varies by city and school.
ITEMS = {
    "recycling": [
        "plastic bottle", "aluminum can", "glass bottle", "cardboard box",
        "sheet of paper", "newspaper", "milk carton", "plastic container",
    ],
    "compost": [
        "banana peel", "apple core", "orange peel", "food scraps",
        "used napkin", "tea bag", "coffee grounds",
    ],
    "landfill": [
        "plastic bag", "chip bag", "candy wrapper", "styrofoam",
        "plastic straw", "plastic cutlery",
    ],
}
BIN_COLORS = {  # BGR
    "recycling": (255, 120, 0),
    "compost": (0, 160, 0),
    "landfill": (60, 60, 60),
    "none": (120, 120, 120),
}


def build_model(weights: str):
    model = YOLOE(weights)
    names = [item for items in ITEMS.values() for item in items]
    model.set_classes(names)  # turns the phrases into the model's classes
    item_to_bin = {item: b for b, items in ITEMS.items() for item in items}
    return model, item_to_bin


def choose_bin(result, item_to_bin: dict, threshold: float) -> tuple[str, str]:
    """Sort by the most confident detection. Unsure items go to landfill."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return "none", "no item detected"
    best = int(boxes.conf.argmax())
    item = result.names[int(boxes.cls[best])]
    conf = float(boxes.conf[best])
    if conf < threshold:
        return "landfill", f"unsure: {item} {conf:.0%}"
    return item_to_bin[item], f"{item} {conf:.0%}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="yoloe-26s-seg.pt", help="YOLOE weights")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--threshold", type=float, default=0.40,
                    help="minimum confidence to sort out of landfill")
    ap.add_argument("--min-conf", type=float, default=0.20,
                    help="minimum confidence to draw a box")
    ap.add_argument("--width", type=int, default=640, help="camera capture width")
    ap.add_argument("--height", type=int, default=480,
                    help="camera capture height; many webcams crop (zoom) at 640x480")
    ap.add_argument("--imgsz", type=int, default=320,
                    help="model input size; bigger is slower but sees more detail")
    args = ap.parse_args()

    print("Loading model (the first run downloads it)...")
    model, item_to_bin = build_model(args.model)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}; try --camera 1")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.min_conf,
                               verbose=False)[0]
        fps = 1.0 / max(time.time() - t0, 1e-6)

        bin_name, detail = choose_bin(result, item_to_bin, args.threshold)
        view = result.plot(masks=False)  # draws the boxes and labels
        w = view.shape[1]
        cv2.rectangle(view, (0, 0), (w, 70), BIN_COLORS[bin_name], -1)
        cv2.putText(view, bin_name.upper(), (10, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(view, f"{detail} | {fps:.1f} fps", (w - 330, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Automatic Sorting Trash Bin", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
