"""One-shot check of what the camera, the model and the cloud each see.

Put an item on the tray, then:

    python vision/check_camera.py --model best_v02_ncnn_model
    python vision/check_camera.py --model best_v02_ncnn_model --cloud

Mark which part of the picture is the tray (drag a box, then Enter):

    python vision/check_camera.py --pick-tray

Saves the frame as check.jpg (with boxes as check_boxes.jpg) and prints every
box the model finds down to 5% confidence, so you can tell "the model sees it
but weakly" apart from "the model sees nothing at all".
"""
import argparse

import cv2
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model")
    ap.add_argument("--pick-tray", action="store_true",
                    help="drag a box around the tray and print TRAY_ROI")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--cloud", action="store_true", help="also ask the cloud model")
    args = ap.parse_args()
    if not (args.model or args.pick_tray):
        ap.error("--model or --pick-tray is required")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    for _ in range(15):            # let exposure settle
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"no picture from camera {args.camera}: check the USB cable")
    if args.pick_tray:
        x, y, w, h = cv2.selectROI("drag a box around the tray, then Enter", frame)
        H, W = frame.shape[:2]
        print(f"In hardware/bin_config.py set:\nTRAY_ROI = "
              f"({x / W:.3f}, {y / H:.3f}, {w / W:.3f}, {h / H:.3f})")
        return
    cv2.imwrite("check.jpg", frame)
    print(f"camera: {frame.shape[1]}x{frame.shape[0]}, mean brightness "
          f"{frame.mean():.0f}/255 (under ~40 is too dark), saved check.jpg")

    model = YOLO(args.model, task="detect")
    result = model.predict(frame, imgsz=args.imgsz, conf=0.05, verbose=False)[0]
    boxes = sorted(zip(result.boxes.conf.tolist(), result.boxes.cls.tolist()), reverse=True)
    if not boxes:
        print("model: no boxes at all, even at 5%")
    for c, k in boxes[:8]:
        print(f"model: {result.names[int(k)]:<14} {c:.0%}")
    cv2.imwrite("check_boxes.jpg", result.plot())

    if args.cloud:
        from cloud_classifier import CloudClassifier
        answer = CloudClassifier(timeout=15).classify(frame, list(result.names.values()))
        print(f"cloud: {answer}")


if __name__ == "__main__":
    main()
