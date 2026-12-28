"""Collect every run's scores.json under an outputs folder into one table.

Each run lives in outputs/<model>/<run>/ (see scripts/common/run_record.py)
and is scored by scripts/evaluation/evaluate.py into scores.json. This prints one
Markdown row per scored run, in percent, so the numbers in the notes and the
report can be regenerated from the raw outputs.

Columns depend on the evaluator: "aitod" and "aitod-fast" report the AI-TOD
size bins (very tiny < 8 px, tiny 8-16, small 16-32, medium >= 32; sides are
sqrt(area)), AR at 1,500 detections and optimal LRP; "coco" reports the
COCO bins (small < 32, medium 32-96, large >= 96) and AR at 100.

--scores-file picks another file from each run folder, e.g.
scores-mapped.json, written by evaluate.py --cat-ids for the four AI-TOD-v2
classes COCO-trained models can predict.

Usage:
  python3 scripts/evaluation/collect_scores.py /workspace/outputs [--kind aitod]
  python3 scripts/evaluation/collect_scores.py outputs --kind coco --runs coco-val
  python3 scripts/evaluation/collect_scores.py outputs --scores-file scores-mapped.json
  python3 scripts/evaluation/collect_scores.py outputs --per-class    # AP per class

--per-class prints AP per class (all sizes) for runs whose scores.json has
"per_class" (written by evaluate.py since 22 December 2026); the column
header gives each class's number of ground-truth boxes in the first run's
annotation file (v1 and v2 counts differ). Classes are matched by name.
"""
import argparse
import glob
import json
import os

# Index of each number in evaluate.py's "stats" list, per evaluator family.
AITOD_COLUMNS = [  # cocoapi-aitod order; faster-coco-eval-aitod matches it
    ("AP", 0), ("AP50", 2), ("AP75", 3), ("AP vt", 4), ("AP t", 5),
    ("AP s", 6), ("AP m", 7), ("AR@1500", 10), ("AR vt", 11), ("AR t", 12),
    ("AR s", 13), ("AR m", 14), ("oLRP", 15), ("oLRP loc", 16),
    ("oLRP FP", 17), ("oLRP FN", 18),
]
COCO_COLUMNS = [
    ("AP", 0), ("AP50", 1), ("AP75", 2), ("AP s", 3), ("AP m", 4),
    ("AP l", 5), ("AR@100", 8), ("AR s", 9), ("AR m", 10), ("AR l", 11),
]


def family(kind):
    return "coco" if kind == "coco" else "aitod"


def load_runs(outputs, runs=None, scores_file="scores.json"):
    rows = []
    for path in sorted(glob.glob(os.path.join(outputs, "*", "*", scores_file))):
        run_dir = os.path.dirname(path)
        model, run = run_dir.split(os.sep)[-2:]
        if runs and run not in runs:
            continue
        with open(path) as f:
            scores = json.load(f)
        if not scores.get("stats"):
            continue
        rows.append({"model": model, "run": run, "scores": scores,
                     "ann": os.path.basename(scores["ann_file"])})
    return rows


def fmt(value):
    # Evaluators report -1 for a bin with no ground truth.
    return "n/a" if value < 0 else f"{100 * value:.1f}"


def table(rows, kind):
    columns = COCO_COLUMNS if family(kind) == "coco" else AITOD_COLUMNS
    rows = [r for r in rows if family(r["scores"]["kind"]) == family(kind)]
    head = ["model", "run", "annotations", "detections"] + [c for c, _ in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        stats = r["scores"]["stats"]
        cells = [r["model"], r["run"], r["ann"], f'{r["scores"]["num_predictions"]:,}']
        cells += [fmt(stats[i]) if i < len(stats) else "n/a" for _, i in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_class_table(rows):
    rows = [r for r in rows if r["scores"].get("per_class")]
    if not rows:
        return ""
    classes = rows[0]["scores"]["per_class"]
    head = ["model", "run"] + [f'{c["name"]} ({c["num_gt"]})' for c in classes]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        # by name: AI-TOD v1 numbers the classes 1-8, v2 0-7
        by_name = {c["name"]: c for c in r["scores"]["per_class"]}
        cells = [r["model"], r["run"]]
        cells += [fmt(by_name[c["name"]]["AP"]) if c["name"] in by_name else "n/a"
                  for c in classes]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outputs")
    parser.add_argument("--kind", choices=["coco", "aitod"], default="aitod",
                        help="which evaluator family to tabulate")
    parser.add_argument("--runs", nargs="*", help="only these run names")
    parser.add_argument("--scores-file", default="scores.json")
    parser.add_argument("--per-class", action="store_true")
    args = parser.parse_args()
    rows = load_runs(args.outputs, args.runs, args.scores_file)
    print(per_class_table(rows) if args.per_class else table(rows, args.kind))


if __name__ == "__main__":
    main()
