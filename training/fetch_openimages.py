"""Download a few Open Images classes as a small YOLO dataset.

Open Images (Google, CC BY 4.0) has boxed photos of everyday objects that
trash datasets skip, like pens, forks and cans. This uses only its
validation and test splits, whose label files are small (~100 MB total),
instead of the 2 GB training one. That gives a few hundred images per class.

    python training/fetch_openimages.py --out C:\\trashbin\\openimages --classes Pen Fork Spoon "Tin can"

Writes train/ (from Open Images test) and valid/ (from Open Images
validation) plus a data.yaml, the same layout as a Roboflow export, so it
can go straight into remap_dataset.py. Class names must match Open Images
exactly: https://storage.googleapis.com/openimages/web/visualizer/index.html
"""
import argparse
import csv
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

META = "https://storage.googleapis.com/openimages"
CLASS_LIST = f"{META}/v7/oidv7-class-descriptions-boxable.csv"
BOXES = {"train": f"{META}/v5/test-annotations-bbox.csv",
         "valid": f"{META}/v5/validation-annotations-bbox.csv"}
IMAGE_URL = {"train": "https://s3.amazonaws.com/open-images-dataset/test/{}.jpg",
             "valid": "https://s3.amazonaws.com/open-images-dataset/validation/{}.jpg"}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="folder to create")
    ap.add_argument("--classes", nargs="+", required=True, help='e.g. Pen Fork "Tin can"')
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    out = Path(args.out)
    cache = out / "_metadata"
    cache.mkdir(parents=True, exist_ok=True)

    with fetch(CLASS_LIST, cache / "classes.csv").open(encoding="utf-8") as f:
        mid_by_name = {name: mid for mid, name in csv.reader(f)}
    missing = [c for c in args.classes if c not in mid_by_name]
    if missing:
        raise SystemExit(f"not Open Images classes: {missing}")
    class_id = {mid_by_name[c]: i for i, c in enumerate(args.classes)}

    for split, url in BOXES.items():
        boxes = defaultdict(list)   # image id -> YOLO label lines
        skip = set()
        with fetch(url, cache / f"{split}.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = class_id.get(r["LabelName"])
                if cid is None:
                    continue
                if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                    skip.add(r["ImageID"])   # a box around a pile, or a drawing
                    continue
                x0, x1 = float(r["XMin"]), float(r["XMax"])
                y0, y1 = float(r["YMin"]), float(r["YMax"])
                boxes[r["ImageID"]].append(
                    f"{cid} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")

        per_class = defaultdict(int)
        chosen = []
        for image_id, lines in boxes.items():
            if image_id in skip:
                continue
            cids = {int(line.split()[0]) for line in lines}
            if args.max_per_class and all(per_class[c] >= args.max_per_class for c in cids):
                continue
            for c in cids:
                per_class[c] += 1
            chosen.append(image_id)

        img_dir, lbl_dir = out / split / "images", out / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        def get(image_id: str) -> bool:
            dest = img_dir / f"{image_id}.jpg"
            try:
                if not dest.exists():
                    urllib.request.urlretrieve(IMAGE_URL[split].format(image_id), dest)
            except OSError as e:
                print(f"  skipped {image_id}: {e}")
                return False
            (lbl_dir / f"{image_id}.txt").write_text("\n".join(boxes[image_id]) + "\n")
            return True

        print(f"{split}: downloading {len(chosen)} images...")
        with ThreadPoolExecutor(16) as pool:
            done = sum(pool.map(get, chosen))
        counts = ", ".join(f"{args.classes[c]} {n}" for c, n in sorted(per_class.items()))
        print(f"{split}: {done} images ({counts})")

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(args.classes))
    (out / "data.yaml").write_text(
        f"train: train/images\nval: valid/images\nnames:\n{names}\n")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
