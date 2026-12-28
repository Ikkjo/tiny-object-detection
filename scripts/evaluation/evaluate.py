"""Score a predictions.json against a COCO-format annotation file.

kind "coco" uses pycocotools; kind "aitod" uses cocoapi-aitod
(aitodpycocotools), which reports the AI-TOD size bins (very tiny, tiny,
small, medium) and is what published AI-TOD-v2 results use.
kind "aitod-fast" uses faster-coco-eval-aitod (the C++ evaluator Dome-DETR
uses), with the same bins and limits; it scores a run with millions of
detections in minutes instead of over an hour. On the CenterNet DLA-34
AI-TOD-v2 run it gave the same 19 numbers as "aitod" (largest difference
3e-17; docs/specs/baseline-runs-design.md, section 2).

Usage:
  python3 scripts/evaluation/evaluate.py --ann ann.json --pred predictions.json \
      --kind aitod --out scores.json [--cat-ids 0 3 5 6]

--cat-ids averages over those classes only, e.g. the four AI-TOD-v2 classes
a COCO-trained model can predict (airplane 0, ship 3, vehicle 5, person 6).
"""
import argparse
import contextlib
import io
import json


def evaluate(ann_file, pred_file, kind, cat_ids=None):
    if kind == "coco":
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    elif kind == "aitod":
        from aitodpycocotools.coco import COCO
        from aitodpycocotools.cocoeval import COCOeval
    elif kind == "aitod-fast":
        from faster_coco_eval_aitod import COCO
        from faster_coco_eval_aitod import COCOeval_faster as COCOeval
    else:
        raise ValueError(f"unknown kind {kind!r}")
    with open(pred_file) as f:
        preds = json.load(f)
    result = {"kind": kind, "ann_file": ann_file, "pred_file": pred_file,
              "num_predictions": len(preds), "cat_ids": cat_ids}
    if not preds:
        return {**result, "stats": None, "summary": "no predictions"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(ann_file)
        dt = gt.loadRes(preds)
        if kind == "aitod-fast":
            # It logs its summary unless told to print, and keeps only the
            # first 12 numbers in .stats; .all_stats has the rest (AR by
            # size, oLRP), in the same order as cocoapi-aitod's .stats.
            ev = COCOeval(gt, dt, "bbox", print_function=print)
        else:
            ev = COCOeval(gt, dt, "bbox")
        if cat_ids:
            ev.params.catIds = sorted(cat_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    stats = getattr(ev, "all_stats", ev.stats)
    return {**result, "maxDets": [int(m) for m in ev.params.maxDets],
            "stats": [float(s) for s in stats], "per_class": per_class(ev, gt),
            "ap_by_max_dets": ap_by_max_dets(ev), "summary": buf.getvalue()}


def ap_by_max_dets(ev):
    """AP (IoU 0.50:0.95, all sizes) at each detection limit in
    params.maxDets, e.g. {"1": ..., "100": ..., "1500": ...}. The last one is
    stats[0]. Published numbers are sometimes at 100 detections per image
    (MMDetection's default), so this lets us compare like with like."""
    import numpy as np
    precision = np.asarray(ev.eval["precision"])
    out = {}
    for i, m in enumerate(ev.params.maxDets):
        p = precision[:, :, :, 0, i]
        p = p[p > -1]
        out[str(int(m))] = float(p.mean()) if p.size else -1.0
    return out


def per_class(ev, gt):
    """AP and AP50 per category (all sizes, largest maxDets), with the number
    of ground-truth boxes, from the precision array accumulate() filled:
    precision[iou, recall, category, area, maxDets], -1 where undefined."""
    import numpy as np
    precision = np.asarray(ev.eval["precision"])
    iou50 = int(np.argmin(np.abs(np.asarray(ev.params.iouThrs) - 0.5)))

    def mean(p):
        p = p[p > -1]
        return float(p.mean()) if p.size else -1.0

    rows = []
    for k, cat_id in enumerate(ev.params.catIds):
        p = precision[:, :, k, 0, -1]
        rows.append({"category_id": int(cat_id), "name": gt.cats[cat_id]["name"],
                     "num_gt": len(gt.getAnnIds(catIds=[cat_id])),
                     "AP": mean(p), "AP50": mean(p[iou50])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ann", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--kind", choices=["coco", "aitod", "aitod-fast"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cat-ids", type=int, nargs="+",
                        help="average over these category ids only (default: all)")
    args = parser.parse_args()
    out = evaluate(args.ann, args.pred, args.kind, args.cat_ids)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(out["summary"])


if __name__ == "__main__":
    main()
