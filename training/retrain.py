"""Retrain the detector on the open dataset plus photos collected by the bin.

Run on the training PC (GPU), not the Pi:

    python training/retrain.py --dataset C:\\trashbin\\data --collected C:\\trashbin\\collected --weights C:\\trashbin\\runs\\detect\\train-3\\weights\\best.pt

Other open datasets can be added too, once remap_dataset.py has given them
our class ids:  --extra-dataset C:\\trashbin\\paperplastic_remapped

What it does:
1. Splits the collected photos into train/val. The newest 20% go to val, so
   items photographed last (usually different items) are held out instead of
   near-duplicate shots of the same item landing on both sides.
2. Writes data_combined.yaml listing the open dataset AND the collected photos.
   Collected train photos are listed --oversample times so a few dozen of
   your photos aren't drowned out by 10k internet images.
3. Adds any new classes found in the collected labels (e.g. LANDFILL = id 6).
4. Fine-tunes starting from your current best.pt.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import YAML

# Must match --extra-classes in vision/sort_demo.py, in the same order.
EXTRA_CLASSES = ["LANDFILL"]


def split_collected(collected: Path, out: Path, val_frac: float) -> tuple[int, int]:
    images = sorted((collected / "images").glob("*.jpg"))  # names are timestamps
    n_val = int(len(images) * val_frac)
    splits = {"train": images[: len(images) - n_val], "val": images[len(images) - n_val:]}
    for split, files in splits.items():
        for sub in ("images", "labels"):
            d = out / split / sub
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        for img in files:
            label = collected / "labels" / f"{img.stem}.txt"
            if label.exists():
                shutil.copy2(img, out / split / "images" / img.name)
                shutil.copy2(label, out / split / "labels" / label.name)
    return (len(list((out / "train" / "images").iterdir())),
            len(list((out / "val" / "images").iterdir())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, help="folder with the open dataset's data.yaml")
    ap.add_argument("--collected", help="the bin's collected/ folder (optional)")
    ap.add_argument("--extra-dataset", action="append", default=[],
                    help="a remapped dataset folder to add (repeatable)")
    ap.add_argument("--weights", required=True, help="current best.pt to start from")
    ap.add_argument("--oversample", type=int, default=5,
                    help="how many times to repeat your own photos in training")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8, help="lower it if the GPU runs out of memory")
    ap.add_argument("--workers", type=int, default=2,
                    help="image-loading processes; lower it if training crashes with "
                         "'DataLoader worker exited unexpectedly' (out of RAM)")
    ap.add_argument("--hours", type=float, default=0,
                    help="stop after this many hours and keep the best model (0 = no limit)")
    ap.add_argument("--dry-run", action="store_true", help="write the yaml but don't train")
    args = ap.parse_args()

    dataset = Path(args.dataset).resolve()
    src = YAML.load(dataset / "data.yaml")
    names = list(src["names"].values()) if isinstance(src["names"], dict) else list(src["names"])
    if args.collected or args.extra_dataset:  # where new classes like LANDFILL come from
        for extra in EXTRA_CLASSES:
            if extra not in names:
                names.append(extra)

    split_dir = dataset.parent / "collected_split"
    n_train = n_val = 0
    if args.collected:
        n_train, n_val = split_collected(Path(args.collected), split_dir, args.val_frac)
        print(f"collected photos: {n_train} train (x{args.oversample}), {n_val} val")
    extra_train, extra_val = [], []
    for d in map(lambda p: Path(p).resolve(), args.extra_dataset):
        if (d / "train" / "images").exists():
            extra_train.append(str(d / "train" / "images"))
        if (d / "valid" / "images").exists():
            extra_val.append(str(d / "valid" / "images"))

    combined = {
        "train": [str(dataset / "train" / "images")] + extra_train
                 + ([str(split_dir / "train" / "images")] * args.oversample if n_train else []),
        "val": [str(dataset / "valid" / "images")] + extra_val
               + ([str(split_dir / "val" / "images")] if n_val else []),
        "nc": len(names),
        "names": names,
    }
    out_yaml = dataset.parent / "data_combined.yaml"
    YAML.save(out_yaml, combined)
    print(f"wrote {out_yaml}")
    print("classes:", {i: n for i, n in enumerate(names)})
    if args.dry_run:
        return

    # save_period keeps a checkpoint every 5 epochs; resume a crashed run with
    #   yolo train resume model=runs/detect/<run>/weights/last.pt
    YOLO(args.weights).train(data=str(out_yaml), epochs=args.epochs, imgsz=640,
                             batch=args.batch, workers=args.workers, cache=False,
                             time=args.hours or None, save_period=5,
                             patience=10, device=0, project=str(dataset.parent / "runs"))


if __name__ == "__main__":
    main()
