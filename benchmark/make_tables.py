"""
Rebuild the paper's results tables (COCO-pretrained and VisDrone-fine-tuned
weights) from the benchmark summary CSVs, plus per-region precision from the
per-image CSVs.

Usage (from the repository root):
    python benchmark/make_tables.py                      # published results
    python benchmark/make_tables.py --results results/reproduced
"""

import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ORDER = ["Full-image", "SAHI-320", "SAHI-480", "ASAHI-paper",
         "Adaptive-A", "Adaptive-B", "Adaptive-C"]
COLUMNS = ["Method", "Slices", "Rel. cost", "Det", "P", "R", "F1",
           "mAP50", "mAP50-95", "Conf", "Far R", "Mid R", "Near R"]


def r3(x):
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summary_rows(results, weights):
    rows = read_csv(results / weights / "visdrone_summary.csv")
    rows += read_csv(results / "full_image" / weights / "visdrone_summary.csv")
    return {r["method"]: r for r in rows}


def region_precision(results, weights):
    rows = read_csv(results / weights / "visdrone_per_image.csv")
    rows += read_csv(results / "full_image" / weights / "visdrone_per_image.csv")
    out = {}
    for m in ORDER:
        mr = [r for r in rows if r["method"] == m]
        if mr:
            out[m] = [sum(float(r[f"{k}_precision"]) for r in mr) / len(mr)
                      for k in ("far", "mid", "near")]
    return out


def print_table(title, header, rows):
    print(f"\n{title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=REPO / "results" / "paper")
    args = ap.parse_args()

    for weights, title in [("coco", "COCO-pretrained YOLOv8s (640 px)"),
                           ("finetuned", "VisDrone-fine-tuned YOLOv8s (960 px)")]:
        s = summary_rows(args.results, weights)
        base = float(s["SAHI-320"]["avg_slices"])
        rows = []
        for m in ORDER:
            r = s[m]
            rows.append([
                m, r["avg_slices"], f"{float(r['avg_slices']) / base:.2f}x",
                r["avg_detections"], r3(r["avg_precision"]), r3(r["avg_recall"]),
                r3(r["avg_f1"]), r3(r["mAP50"]), r3(r["mAP50_95"]),
                r3(r["avg_confidence"]), r3(r["avg_far_recall"]),
                r3(r["avg_mid_recall"]), r3(r["avg_near_recall"]),
            ])
        print_table(title, COLUMNS, rows)

        prec = region_precision(args.results, weights)
        print_table(f"{title}: mean per-image precision by region",
                    ["Method", "Far P", "Mid P", "Near P"],
                    [[m] + [f"{v:.3f}" for v in prec[m]] for m in ORDER if m in prec])


if __name__ == "__main__":
    main()
