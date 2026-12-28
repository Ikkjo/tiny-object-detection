"""What CenterNet's heatmap, output stride and 3x3 peak finding do to tiny objects.

Prints four groups of numbers used in
docs/literature/centernet-tiny-object-problems.md:

1. Gaussian radius thresholds: the smallest square box (in input pixels) that
   gets a heatmap Gaussian of radius >= 1 and >= 2 at each output stride,
   using CenterNet's own gaussian_radius (min_overlap 0.7) on the box size
   divided by the stride and rounded up, as in CenterNet's ctdet.py.
2. Box IoU when the predicted centre is off by d px in both x and y and the
   size is right, for square boxes of several sizes. Shows how much a
   sub-cell localisation error costs a tiny box compared with a COCO-sized one.
3. Cost of CenterNet's DLA-34 output heads (heatmap, size, offset) at each
   stride: one 3x3 conv 64->256, ReLU, one 1x1 conv 256->out, per head, at
   every output cell (head_conv 256 for DLA, as in CenterNet's opts.py). Only
   the heads are counted, not the backbone or the upsampling neck.
4. Per-dataset figures for a COCO-format annotation file, at one or more input
   scales and strides:
     - median box size in output cells
     - share of objects whose Gaussian has radius 0 (one positive cell)
     - share of objects that share their centre cell with another object of
       the same class (they become one heatmap peak)
     - share of objects with another same-class centre inside the 3x3 window
       around their own centre cell (CenterNet's 3x3 max-pool can suppress
       one of the two peaks)
   Crowd boxes (iscrowd = 1) are left out.

--scale multiplies every box and centre before the stride is applied:
1.0 is native resolution; "fit512" scales each image so its longest side is
512 px, which is what CenterNet's default COCO training and testing do
(input_res 512, ignoring the random 0.6-1.4 training rescale).

Usage:
  python3 -I scripts/data_stats/centernet_target_geometry.py [ann.json ...]
      [--strides 1 2 4] [--scales 1.0 fit512] [--input 800 800] [--classes 8]
      [--json out.json]
"""
import argparse
import collections
import json
import math
import statistics


def gaussian_radius(det_size, min_overlap=0.7):
    """Copied from CenterNet src/lib/utils/image.py (numpy replaced by math)."""
    height, width = det_size
    a1 = 1
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def radius_for(w, h, stride):
    """Integer radius CenterNet draws for a w x h box (input px) at this stride."""
    return max(0, int(gaussian_radius((math.ceil(h / stride), math.ceil(w / stride)))))


def radius_thresholds(strides):
    rows = []
    for s in strides:
        row = {"stride": s}
        for r in (1, 2):
            size = next(x / 10 for x in range(1, 5000) if radius_for(x / 10, x / 10, s) >= r)
            row[f"min_square_side_for_radius_{r}"] = size
        rows.append(row)
    return rows


def iou_shift(side, d):
    """IoU of two side x side squares offset by d in x and in y."""
    inter = max(0.0, side - d) ** 2
    return inter / (2 * side * side - inter)


def head_cost(strides, input_hw, classes, feat=64, head_conv=256):
    rows = []
    h, w = input_hw
    for s in strides:
        cells = math.ceil(h / s) * math.ceil(w / s)
        macs = 0
        for out in (classes, 2, 2):  # heatmap, size, offset
            macs += cells * (feat * head_conv * 9 + head_conv * out)
        rows.append({"stride": s, "output": f"{math.ceil(h / s)}x{math.ceil(w / s)}",
                     "cells": cells, "head_gmacs": macs / 1e9,
                     "feature_map_mb_fp32": cells * feat * 4 / 2 ** 20})
    return rows


def dataset_figures(path, strides, scales):
    with open(path) as f:
        data = json.load(f)
    longest = {im["id"]: max(im["width"], im["height"]) for im in data["images"]}
    anns = [a for a in data["annotations"] if not a.get("iscrowd", 0)
            and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    out = {"annotation_file": path, "objects": len(anns), "rows": []}
    for scale in scales:
        for s in strides:
            sizes, r0 = [], 0
            cells = collections.defaultdict(collections.Counter)  # (img, cls) -> cell counts
            for a in anns:
                k = 512 / longest[a["image_id"]] if scale == "fit512" else float(scale)
                x, y, w, h = (v * k for v in a["bbox"])
                sizes.append(math.sqrt(w * h) / s)
                if radius_for(w, h, s) == 0:
                    r0 += 1
                cx, cy = int((x + w / 2) / s), int((y + h / 2) / s)
                cells[(a["image_id"], a["category_id"])][(cx, cy)] += 1
            same_cell = window = 0
            for counter in cells.values():
                for (cx, cy), n in counter.items():
                    if n > 1:
                        same_cell += n
                    others = sum(counter.get((cx + dx, cy + dy), 0)
                                 for dx in (-1, 0, 1) for dy in (-1, 0, 1)) - 1
                    if others > 0:
                        window += n
            n = len(anns)
            out["rows"].append({
                "scale": scale, "stride": s,
                "median_size_cells": statistics.median(sizes),
                "radius0_share": r0 / n,
                "same_cell_same_class_share": same_cell / n,
                "in_3x3_window_same_class_share": window / n})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("ann", nargs="*", help="COCO-format annotation files")
    p.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--scales", nargs="+", default=["1.0", "fit512"])
    p.add_argument("--input", type=int, nargs=2, default=[800, 800], metavar=("H", "W"))
    p.add_argument("--classes", type=int, default=8)
    p.add_argument("--json")
    args = p.parse_args()
    scales = [s if s == "fit512" else float(s) for s in args.scales]

    summary = {"radius_thresholds": radius_thresholds(args.strides)}
    print("1. Smallest square box (input px) that gets a Gaussian radius >= 1 / >= 2")
    for r in summary["radius_thresholds"]:
        print(f"   stride {r['stride']}: {r['min_square_side_for_radius_1']} px / "
              f"{r['min_square_side_for_radius_2']} px")

    sides, shifts = [6, 8, 12, 16, 32, 56], [0.5, 1, 2, 4]
    summary["iou_shift"] = [{"side": a, **{f"d{d}": iou_shift(a, d) for d in shifts}} for a in sides]
    print("\n2. IoU when the centre is off by d px in x and in y (size correct)")
    print("   side  " + "  ".join(f"d={d:<4}" for d in shifts))
    for a in sides:
        print(f"   {a:>4}  " + "  ".join(f"{iou_shift(a, d):.2f}  " for d in shifts))

    summary["head_cost"] = head_cost(args.strides, args.input, args.classes)
    print(f"\n3. DLA-34 output heads at {args.input[0]}x{args.input[1]} input, "
          f"{args.classes} classes (heads only)")
    for r in summary["head_cost"]:
        print(f"   stride {r['stride']}: output {r['output']}, {r['head_gmacs']:.1f} GMACs, "
              f"64-channel feature map {r['feature_map_mb_fp32']:.0f} MB (fp32)")

    summary["datasets"] = []
    for path in args.ann:
        d = dataset_figures(path, args.strides, scales)
        summary["datasets"].append(d)
        print(f"\n4. {path}: {d['objects']} objects")
        for r in d["rows"]:
            print(f"   scale {str(r['scale']):>6}, stride {r['stride']}: median size "
                  f"{r['median_size_cells']:.1f} cells, radius 0 {r['radius0_share']:.1%}, "
                  f"same cell {r['same_cell_same_class_share']:.1%}, "
                  f"3x3 window {r['in_3x3_window_same_class_share']:.1%}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
