"""Run an MMDetection 3.x detector on a COCO-format dataset.

Supports CornerNet (Hourglass-104) and CenterNet Update (R-50 FPN) with their
published COCO weights. Uses init_detector / inference_detector with the
model's own config, changed only by:
  --scale   AI-TOD runs: enlarge images by this factor (a Resize step);
            omit for COCO runs, which keep the config's own resizing
  --K       per-image detection limit (max_per_img, and corner_topk or
            nms_pre when they are lower)
  --target  coco or aitod (map to AI-TOD-v2, drop the rest)
For images in --sample, a forward hook on the head keeps the heatmaps:
CornerNet's top-left and bottom-right corner heatmaps (last hourglass stack),
CenterNet Update's finest-level (stride 8) centre heatmap.
Flip testing (CornerNet's published 41.2 AP) is done with MMDetection's own
tools/test.py --tta, see docs/baseline-runs.md.

Usage (on the pod, env-modern):
  python scripts/inference/run_mmdet.py --family cornernet --model cornernet-hourglass104 \
      --config /workspace/code/mmdetection/configs/cornernet/cornernet_hourglass104_8xb6-210e-mstest_coco.py \
      --weights /workspace/checkpoints/cornernet-hourglass104/<file>.pth \
      --ann ... --images ... --target aitod --scale 1 --K 1500 \
      --run aitod-test-1x-k1500 --outputs /workspace/outputs --sample ...
"""
import argparse
import datetime
import functools
import json
import os
import sys

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/
sys.path.insert(0, SCRIPTS)  # so that common/ imports

from common.classes import AITOD_MAPPED_COCO_INDICES, COCO_IDS, coco_index  # noqa: E402
from common.heatmaps import crop_to_image, peaks_3x3, save_internals  # noqa: E402
from common.mmdet_cfg import adapt_test_pipeline, set_max_detections  # noqa: E402
from common.predictions import to_records  # noqa: E402
from common.run_record import RunRecord, git_state, sha256_of  # noqa: E402

FAMILIES = ("cornernet", "centernet_update")


def heatmaps_from_head(family, head_out):
    """Sigmoid heatmaps (C, H, W) by name."""
    if family == "cornernet":
        tl_heats, br_heats = head_out[0], head_out[1]
        return {"tl": tl_heats[-1][0].sigmoid(), "br": br_heats[-1][0].sigmoid()}
    cls_scores = head_out[0]
    return {"hm": cls_scores[0][0].sigmoid()}


def image_window(family, metainfo):
    """Top-left corner and size of the image inside the network input."""
    h, w = metainfo["img_shape"][:2]
    if family == "cornernet":
        top, bottom, left, right = metainfo["border"]
        return left, top, right - left, bottom - top
    return 0, 0, w, h


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--target", choices=["coco", "aitod"], required=True)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--scale", type=float, help="AI-TOD runs only; omit for COCO")
    p.add_argument("--run", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--sample")
    p.add_argument("--min-peak", type=float, default=0.01)
    p.add_argument("--limit", type=int)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import numpy as np
    import torch
    from mmdet.apis import inference_detector, init_detector
    from mmengine.config import Config

    cfg = Config.fromfile(args.config)
    cfg.test_dataloader.dataset.pipeline = adapt_test_pipeline(
        cfg.test_dataloader.dataset.pipeline, args.scale)
    cfg.model.test_cfg = set_max_detections(cfg.model.test_cfg, args.K)
    rec = RunRecord(args.outputs, args.model, args.run, overwrite=args.overwrite)
    model = init_detector(cfg, args.weights, device="cuda:0")
    num_dets = None
    if args.family == "cornernet":
        # CornerHead keeps at most num_dets corner pairs before soft-NMS; the
        # default 1000 is not in test_cfg, so set it here, with a 2x margin
        # over K because soft-NMS re-orders the candidates.
        num_dets = max(1000, 2 * args.K)
        model.bbox_head._decode_heatmap = functools.partial(
            model.bbox_head._decode_heatmap, num_dets=num_dets)

    captured = {}
    model.bbox_head.register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("out", out))

    with open(args.ann) as f:
        ann = json.load(f)
    images = ann["images"][: args.limit] if args.limit else ann["images"]
    sample = set()
    if args.sample:
        with open(args.sample) as f:
            sample = set(json.load(f)["image_ids"])
    gt_classes = {}
    for a in ann["annotations"]:
        gt_classes.setdefault(a["image_id"], set()).add(a["category_id"])

    rec.write_json("settings.json", {
        "runner": "run_mmdet.py", "family": args.family, "model": args.model,
        "config": args.config, "weights": args.weights,
        "weights_sha256": sha256_of(args.weights), "ann": args.ann,
        "images": args.images, "target": args.target, "K": args.K,
        "scale": args.scale, "test_cfg": dict(cfg.model.test_cfg),
        "cornernet_num_dets": num_dets,
        "test_pipeline": [dict(s) for s in cfg.test_dataloader.dataset.pipeline],
        "num_images": len(images), "sample": args.sample, "min_peak": args.min_peak,
        "our_repo": git_state(os.path.dirname(SCRIPTS)),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    })

    writer = rec.predictions_writer()
    rec.start(len(images))
    for done, img_info in enumerate(images, 1):
        path = os.path.join(args.images, img_info["file_name"])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        result = inference_detector(model, path)
        inst = result.pred_instances
        labels = inst.labels.cpu().numpy()
        writer.add(to_records(img_info["id"], inst.bboxes.cpu().numpy(),
                              inst.scores.cpu().numpy(),
                              np.array([COCO_IDS[l] for l in labels], dtype=np.int64),
                              args.target, args.K))

        if img_info["id"] in sample:
            if args.target == "aitod":
                channels = list(AITOD_MAPPED_COCO_INDICES)
            else:
                channels = sorted(coco_index(c) for c in gt_classes.get(img_info["id"], ()))
            if channels:
                maps = heatmaps_from_head(args.family, captured["out"])
                # stride = padded input width / heatmap width (CornerNet's
                # input is not an exact multiple of 4)
                stride = (result.metainfo["batch_input_shape"][1]
                          / next(iter(maps.values())).shape[-1])
                x0, y0, ww, hh = image_window(args.family, result.metainfo)
                cropped = {name: crop_to_image(m[channels].detach().cpu().numpy(),
                                               x0, y0, ww, hh, stride)
                           for name, m in maps.items()}
                scale = args.scale or result.metainfo.get("scale_factor", (1.0, 1.0))[0]
                save_internals(rec.path("internals"), img_info["id"], cropped,
                               {n: peaks_3x3(m, args.min_peak) for n, m in cropped.items()},
                               {"channels_coco_index": channels,
                                "stride_in_original_pixels": stride / scale,
                                "image_size": [img_info["width"], img_info["height"]]})
        rec.progress(done)

    writer.close()
    rec.log(f"done: {writer.count} detections")
    rec.close()


if __name__ == "__main__":
    main()
