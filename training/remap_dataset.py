"""Make another YOLO dataset use the same class ids as the main one.

Different datasets name and number their classes differently, e.g. one
uses 0 = "paper", 1 = "plastic bottle" while ours uses 4 = PAPER,
5 = PLASTIC. This copies the dataset with every label rewritten to our ids,
and drops classes that have no match.

    python training/remap_dataset.py --base C:\\trashbin\\data --extra C:\\trashbin\\paperplastic --map "paper=PAPER" "plastic bottle=PLASTIC"

Writes <extra>_remapped/ next to it, ready for retrain.py --extra-dataset.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics.utils import YAML

from retrain import EXTRA_CLASSES  # new classes (e.g. LANDFILL) come after the base ones


def class_names(data_yaml: Path) -> list[str]:
    names = YAML.load(data_yaml)["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="main dataset folder (has data.yaml)")
    ap.add_argument("--extra", required=True, help="dataset folder to remap (has data.yaml)")
    ap.add_argument("--map", nargs="+", required=True,
                    help='pairs like "plastic bottle=PLASTIC"; unlisted classes are dropped')
    args = ap.parse_args()

    base_names = class_names(Path(args.base) / "data.yaml")
    base_names += [c for c in EXTRA_CLASSES if c not in base_names]
    extra = Path(args.extra).resolve()
    extra_names = class_names(extra / "data.yaml")

    remap = {}
    for pair in args.map:
        src, dst = (x.strip() for x in pair.split("=", 1))
        if src not in extra_names:
            raise SystemExit(f'"{src}" is not a class in {extra}: {extra_names}')
        if dst not in base_names:
            raise SystemExit(f'"{dst}" is not a class in the base dataset: {base_names}')
        remap[extra_names.index(src)] = base_names.index(dst)
    print("mapping:", {extra_names[k]: base_names[v] for k, v in remap.items()})
    print("dropping:", [n for i, n in enumerate(extra_names) if i not in remap] or "nothing")

    out = extra.parent / f"{extra.name}_remapped"
    shutil.rmtree(out, ignore_errors=True)
    kept, boxes = 0, 0
    for split in ("train", "valid", "test"):
        img_dir, lbl_dir = extra / split / "images", extra / split / "labels"
        if not img_dir.exists():
            continue
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
        for label in lbl_dir.glob("*.txt"):
            lines = []
            for line in label.read_text().splitlines():
                parts = line.split()
                if parts and int(parts[0]) in remap:
                    lines.append(" ".join([str(remap[int(parts[0])])] + parts[1:]))
            if not lines:
                continue  # nothing we care about in this image
            images = [p for p in img_dir.glob(label.stem + ".*")]
            if not images:
                continue
            shutil.copy2(images[0], out / split / "images" / images[0].name)
            (out / split / "labels" / label.name).write_text("\n".join(lines) + "\n")
            kept += 1
            boxes += len(lines)
    print(f"kept {kept} images with {boxes} boxes -> {out}")


if __name__ == "__main__":
    main()
