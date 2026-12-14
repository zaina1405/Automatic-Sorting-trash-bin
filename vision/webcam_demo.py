"""Live webcam demo: classify the item in view and show which bin it belongs in.

Uses a pretrained YOLOv8 classifier fine-tuned on TrashNet
(Hugging Face: SoyoKaze83/trashnet-clf), so no training is needed to try it.

    python vision/webcam_demo.py
    python vision/webcam_demo.py --camera 1 --threshold 0.8

Press q to quit.
"""
import argparse
import time

import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

MODEL_REPO = "SoyoKaze83/trashnet-clf"
MODEL_FILE = "weights/yolov8.pt"

# TrashNet class -> bin. TrashNet has no food/organics class, so nothing
# maps to compost yet; that needs a model trained on your own images.
CLASS_TO_BIN = {
    "cardboard": "recycling",
    "glass": "recycling",
    "metal": "recycling",
    "paper": "recycling",
    "plastic": "recycling",
    "trash": "landfill",
}
BIN_COLORS = {  # BGR
    "recycling": (255, 120, 0),
    "compost": (0, 160, 0),
    "landfill": (60, 60, 60),
}


def choose_bin(label: str, conf: float, threshold: float) -> tuple[str, str]:
    """Low-confidence items go to landfill so recycling stays uncontaminated."""
    if conf < threshold:
        return "landfill", f"unsure: {label} {conf:.0%}"
    return CLASS_TO_BIN.get(label, "landfill"), f"{label} {conf:.0%}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--threshold", type=float, default=0.70,
                    help="minimum confidence to sort into recycling")
    ap.add_argument("--every", type=int, default=3,
                    help="run the model on every Nth frame")
    args = ap.parse_args()

    model = YOLO(hf_hub_download(MODEL_REPO, MODEL_FILE), task="classify")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}; try --camera 1")

    label, conf, fps = "-", 0.0, 0.0
    frame_no, t_last = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        if frame_no % args.every == 0:
            result = model(frame, imgsz=224, verbose=False)[0]
            label = result.names[int(result.probs.top1)]
            conf = float(result.probs.top1conf)
            now = time.time()
            fps = 1.0 / (now - t_last)
            t_last = now

        bin_name, detail = choose_bin(label, conf, args.threshold)
        w = frame.shape[1]
        cv2.rectangle(frame, (0, 0), (w, 70), BIN_COLORS[bin_name], -1)
        cv2.putText(frame, bin_name.upper(), (10, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.putText(frame, f"{detail} | {fps:.1f} inf/s", (w - 300, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Automatic Sorting Trash Bin", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
