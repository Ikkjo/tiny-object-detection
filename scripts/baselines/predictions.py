"""Turn detector output into COCO-format result records.

Input boxes are [x1, y1, x2, y2] in original image pixels, with COCO category
ids. With target "aitod", ids are mapped to AI-TOD-v2 and detections of
unmapped classes are dropped. Records are sorted by score and capped at
max_dets (1,500 for AI-TOD-v2, which is what its evaluation counts).
"""
import numpy as np

from .classes import COCO_TO_AITOD


def to_records(image_id, boxes_xyxy, scores, coco_category_ids, target, max_dets):
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    cats = np.asarray(coco_category_ids, dtype=np.int64).reshape(-1)
    if not len(boxes) == len(scores) == len(cats):
        raise ValueError(f"lengths differ: {len(boxes)} boxes, "
                         f"{len(scores)} scores, {len(cats)} ids")
    if target == "aitod":
        cats = np.array([COCO_TO_AITOD.get(int(c), -1) for c in cats], dtype=np.int64)
        keep = cats >= 0
        boxes, scores, cats = boxes[keep], scores[keep], cats[keep]
    elif target != "coco":
        raise ValueError(f"unknown target {target!r}")
    order = np.argsort(-scores, kind="stable")[:max_dets]
    records = []
    for i in order:
        x1, y1, x2, y2 = boxes[i]
        records.append({
            "image_id": int(image_id),
            "category_id": int(cats[i]),
            "bbox": [round(float(x1), 2), round(float(y1), 2),
                     round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
            "score": round(float(scores[i]), 5),
        })
    return records
