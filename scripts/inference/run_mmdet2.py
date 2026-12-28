"""Run an MMDetection 2.x detector trained on AI-TOD (TTFNet-GA) on a COCO-format set.

For the Gaussian Assignment fork (github.com/zf020114/GaussianAssignment,
mmdet 2.19.0). Does what that repository's tools/test.py does for one GPU
(build the test dataset and model from the config, load the checkpoint,
single-image forward with rescale=True), with only these changes:
  - the test set's ann_file and img_prefix point at our files;
  - --K sets test_cfg.max_per_img (the config keeps 300) and raises
    nms_pre to at least 2*K (the config keeps 1000), so a run can keep up
    to 1,500 detections per image. Omit --K to keep the config's own values.
Class index i is mapped to the annotation file's category id via the
dataset's cat_ids (CLASSES order, matched by name), so the same run works
with AI-TOD v1 and v2 annotations.

Usage (on the pod, env-ga):
  python scripts/inference/run_mmdet2.py --model ttfnet-ga-darknet53 \
      --code /workspace/code/GaussianAssignment \
      --config /workspace/code/GaussianAssignment/configs_GA/ttfnet_darknet53_aitod_iou_mask_ban_2x.py \
      --weights /workspace/checkpoints/ttfnet-ga-darknet53/epoch_36.pth \
      --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json \
      --images /workspace/data/ai-tod-v2/images/test \
      --run aitod-test-repo-cfg --outputs /workspace/outputs
"""
import argparse
import datetime
import os
import sys

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/
sys.path.insert(0, SCRIPTS)  # so that common/ imports

from common.predictions import to_records  # noqa: E402
from common.run_record import RunRecord, git_state, sha256_of  # noqa: E402

MAX_DETS = 1500  # what the AI-TOD evaluation counts per image


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--code", required=True, help="the fork's checkout (for its commit)")
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--K", type=int, help="max detections per image; omit for the config's")
    p.add_argument("--run", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--limit", type=int, help="first N images only (smoke test)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import numpy as np
    import torch
    import mmdet
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.data.test.ann_file = args.ann
    cfg.data.test.img_prefix = args.images.rstrip("/") + "/"
    cfg.data.test.test_mode = True
    if args.K:
        cfg.model.test_cfg.max_per_img = args.K
        cfg.model.test_cfg.nms_pre = max(cfg.model.test_cfg.get("nms_pre", 0), 2 * args.K)

    dataset = build_dataset(cfg.data.test)
    if args.limit:
        dataset.data_infos = dataset.data_infos[:args.limit]
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=4,
                              dist=False, shuffle=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    ckpt = load_checkpoint(model, args.weights, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0]).eval()

    record = RunRecord(args.outputs, args.model, args.run, overwrite=args.overwrite)
    record.write_json("settings.json", {
        "model": args.model, "config": args.config,
        "weights": args.weights, "weights_sha256": sha256_of(args.weights),
        "checkpoint_meta": {k: str(v)[:200] for k, v in ckpt.get("meta", {}).items()},
        "ann": args.ann, "images": args.images, "target": "native",
        "test_cfg": dict(cfg.model.test_cfg), "classes": list(dataset.CLASSES),
        "cat_ids": list(dataset.cat_ids), "limit": args.limit,
        "code": git_state(args.code),
        "tiny_object_detection": git_state(os.path.dirname(SCRIPTS)),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mmdet": mmdet.__version__,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    writer = record.predictions_writer()
    record.start(len(dataset))
    for i, data in enumerate(loader):
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)[0]
        boxes, scores, cats = [], [], []
        for cls_idx, dets in enumerate(result):
            if len(dets):
                boxes.append(dets[:, :4])
                scores.append(dets[:, 4])
                cats.append(np.full(len(dets), dataset.cat_ids[cls_idx]))
        if boxes:
            boxes, scores, cats = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cats)
        image_id = dataset.data_infos[i]["id"]
        writer.add(to_records(image_id, boxes, scores, cats, "native", MAX_DETS,
                              valid_ids=dataset.cat_ids))
        record.progress(i + 1)
    writer.close()
    record.log(f"done: {len(dataset)} images, {writer.count} records")
    record.close()


if __name__ == "__main__":
    main()
