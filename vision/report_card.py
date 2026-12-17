"""How often the local model (the student) agrees with the cloud (the teacher).

Every sort with --cloud is logged in collected/sorts.csv with both answers.
This tallies them per item type, so you can see which kinds of trash the
local model has learned and which still need the cloud.

    python vision/report_card.py                 # reads collected/sorts.csv
    python vision/report_card.py --log-dir path/to/collected

The same numbers drive --independent in sort_demo.py: once the student has
agreed with the teacher often enough on one item type, it sorts that type on
its own and only checks with the cloud now and then.
"""
import argparse
import csv
import random
from pathlib import Path

MIN_SORTS = 30       # sorts of one type before the student can go it alone
MIN_AGREE = 0.95     # and how often it must have matched the teacher
SPOT_CHECK = 0.1     # even then, ask the teacher this share of the time


class Trust:
    def __init__(self, sorts_csv: Path):
        self.stats = {}          # local label -> [sorts, agreed]
        try:
            with open(sorts_csv, newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("cloud_bin") and row.get("local_label") and row["final_bin"] != "none":
                        self.record(row["local_label"], row["local_bin"], row["final_bin"])
        except OSError:
            pass

    def record(self, label, son_bin, dad_bin) -> None:
        if not label:
            return
        n = self.stats.setdefault(label, [0, 0])
        n[0] += 1
        n[1] += son_bin == dad_bin

    def rate(self, label):
        n, agreed = self.stats.get(label, (0, 0))
        return n, (agreed / n if n else 0.0)

    def trusted(self, label, conf: float, threshold: float) -> bool:
        """True when the student may sort this one alone (minus spot checks)."""
        n, agree = self.rate(label)
        return (n >= MIN_SORTS and agree >= MIN_AGREE and conf >= threshold
                and random.random() >= SPOT_CHECK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", default="collected")
    args = ap.parse_args()
    log = Path(args.log_dir)
    trust = Trust(log / "sorts.csv")
    if not trust.stats:
        raise SystemExit(f"no cloud-checked sorts in {log / 'sorts.csv'} yet")
    total = sum(n for n, _ in trust.stats.values())
    agreed = sum(a for _, a in trust.stats.values())
    print(f"Report card: {agreed}/{total} sorts matched the cloud ({agreed / total:.0%})\n")
    print(f"{'item type':<15}{'sorts':>6}{'agreed':>8}   verdict")
    for label, (n, a) in sorted(trust.stats.items(), key=lambda kv: -kv[1][0]):
        if n >= MIN_SORTS and a / n >= MIN_AGREE:
            verdict = "ready to move out"
        elif n < MIN_SORTS:
            verdict = f"needs {MIN_SORTS - n} more sorts"
        else:
            verdict = "still learning: retrain"
        print(f"{label:<15}{n:>6}{a / n:>8.0%}   {verdict}")
    images = log / "images"
    ready = len(list(images.glob("*.jpg"))) if images.exists() else 0
    print(f"\n{ready} labeled photos waiting in {images} for training/retrain.py")


if __name__ == "__main__":
    main()
