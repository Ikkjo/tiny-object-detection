"""Score a predictions.json against a COCO-format annotation file.

kind "coco" uses pycocotools; kind "aitod" uses cocoapi-aitod
(aitodpycocotools), which reports the AI-TOD size bins (very tiny, tiny,
small, medium) and is what published AI-TOD-v2 results use.

Usage:
  python3 scripts/evaluate.py --ann ann.json --pred predictions.json \
      --kind aitod --out scores.json
"""
import argparse
import contextlib
import io
import json


def evaluate(ann_file, pred_file, kind):
    if kind == "coco":
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    elif kind == "aitod":
        from aitodpycocotools.coco import COCO
        from aitodpycocotools.cocoeval import COCOeval
    else:
        raise ValueError(f"unknown kind {kind!r}")
    with open(pred_file) as f:
        preds = json.load(f)
    result = {"kind": kind, "ann_file": ann_file, "pred_file": pred_file,
              "num_predictions": len(preds)}
    if not preds:
        return {**result, "stats": None, "summary": "no predictions"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(ann_file)
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {**result, "maxDets": [int(m) for m in ev.params.maxDets],
            "stats": [float(s) for s in ev.stats], "summary": buf.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ann", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--kind", choices=["coco", "aitod"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = evaluate(args.ann, args.pred, args.kind)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(out["summary"])


if __name__ == "__main__":
    main()
