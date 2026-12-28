"""Run the official CenterNet (ctdet) on a COCO-format dataset.

Calls the official CtdetDetector (pre_process, process, post_process,
merge_outputs), the same steps as CtdetDetector.run(), so that the heatmap of
sample images can be kept. Test settings are the official ones (--keep_res:
original size padded to a multiple of 32, or 128 for Hourglass), plus:
  --scale   enlarge images by this factor (CenterNet's --test_scales)
  --K       detections per image; also sets the detector's max_per_image,
            which the official code fixes at 100
  --flip    flip testing
  --target  coco (keep COCO ids) or aitod (map to AI-TOD-v2, drop the rest)
Writes outputs/<model>/<run>/: settings.json, predictions.json, run.log and,
for the images in --sample, internals/<image_id>.npz and PNGs.

Usage (on the pod, env-modern):
  python scripts/inference/run_centernet.py --centernet /workspace/code/CenterNet \
      --model centernet-dla34 --arch dla_34 \
      --weights /workspace/checkpoints/centernet-dla34/ctdet_coco_dla_2x.pth \
      --ann /workspace/data/coco/annotations/instances_val2017.json \
      --images /workspace/data/coco/val2017 --target coco --K 100 \
      --run coco-val --outputs /workspace/outputs \
      --sample /workspace/outputs/samples/coco-val.json
"""
import argparse
import datetime
import json
import os
import sys

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/
sys.path.insert(0, SCRIPTS)  # so that common/ imports

from common.classes import AITOD_MAPPED_COCO_INDICES, COCO_IDS, coco_index  # noqa: E402
from common.heatmaps import crop_to_image, peaks_3x3, save_internals  # noqa: E402
from common.predictions import to_records  # noqa: E402
from common.run_record import RunRecord, git_state, sha256_of  # noqa: E402


# Exact COCO mean and std from CenterNet's src/lib/datasets/dataset/coco.py,
# which the official test.py uses; opts().init() alone gives rounded values.
COCO_MEAN = [0.40789654, 0.44719302, 0.47026115]
COCO_STD = [0.28863828, 0.27408164, 0.27809835]


def build_detector(centernet_root, arch, weights, K, scale, flip):
    # src/ holds _init_paths.py, which detectors/exdet.py imports
    sys.path.insert(0, os.path.join(centernet_root, "src"))
    sys.path.insert(0, os.path.join(centernet_root, "src", "lib"))
    from detectors.detector_factory import detector_factory
    from opts import opts
    args = ["ctdet", "--arch", arch, "--load_model", weights, "--keep_res",
            "--K", str(K), "--test_scales", str(scale)]
    if flip:
        args.append("--flip_test")
    opt = opts().init(args)
    opt.mean, opt.std = COCO_MEAN, COCO_STD
    detector = detector_factory[opt.task](opt)
    detector.max_per_image = K
    return detector, opt


def check_weights_loaded(model, weights):
    """CenterNet's load_model only prints a warning for missing or mismatched
    parameters. Fail instead: every checkpoint tensor must match the model."""
    import torch
    state = torch.load(weights, map_location="cpu")["state_dict"]
    state = {k[7:] if k.startswith("module") and not k.startswith("module_list") else k: v
             for k, v in state.items()}
    model_state = model.state_dict()
    # BatchNorm counters are not weights; older checkpoints may lack them
    state = {k: v for k, v in state.items() if not k.endswith("num_batches_tracked")}
    model_state = {k: v for k, v in model_state.items()
                   if not k.endswith("num_batches_tracked")}
    missing = sorted(set(model_state) - set(state))
    unexpected = sorted(set(state) - set(model_state))
    wrong_shape = sorted(k for k in set(state) & set(model_state)
                         if state[k].shape != model_state[k].shape)
    if missing or unexpected or wrong_shape:
        raise RuntimeError(f"weights don't match the model: missing {missing[:5]}, "
                           f"unexpected {unexpected[:5]}, wrong shape {wrong_shape[:5]}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--centernet", required=True, help="official CenterNet checkout")
    p.add_argument("--model", required=True, help="model folder name, e.g. centernet-dla34")
    p.add_argument("--arch", required=True, help="resdcn_18, resdcn_101, dla_34 or hourglass")
    p.add_argument("--weights", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--target", choices=["coco", "aitod"], required=True)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--run", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--sample", help="JSON from scripts/common/sample.py")
    p.add_argument("--min-peak", type=float, default=0.01)
    p.add_argument("--limit", type=int, help="only the first N images (smoke tests)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import cv2
    import numpy as np
    import torch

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

    rec = RunRecord(args.outputs, args.model, args.run, overwrite=args.overwrite)
    detector, opt = build_detector(args.centernet, args.arch, args.weights,
                                   args.K, args.scale, args.flip)
    check_weights_loaded(detector.model, args.weights)
    max_dets = args.K
    rec.write_json("settings.json", {
        "runner": "run_centernet.py", "model": args.model, "arch": args.arch,
        "weights": args.weights, "weights_sha256": sha256_of(args.weights),
        "ann": args.ann, "images": args.images, "target": args.target,
        "K": args.K, "max_per_image": detector.max_per_image, "scale": args.scale,
        "flip": args.flip, "keep_res": True, "pad": opt.pad,
        "mean": opt.mean, "std": opt.std,
        "down_ratio": opt.down_ratio, "num_images": len(images),
        "sample": args.sample, "min_peak": args.min_peak,
        "our_repo": git_state(os.path.dirname(SCRIPTS)),
        "centernet_repo": git_state(args.centernet),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    })

    writer = rec.predictions_writer()
    rec.start(len(images))
    for done, img_info in enumerate(images, 1):
        img = cv2.imread(os.path.join(args.images, img_info["file_name"]))
        if img is None:
            raise FileNotFoundError(img_info["file_name"])
        h, w = img.shape[:2]
        inp, meta = detector.pre_process(img, args.scale)
        output, dets = detector.process(inp.to(opt.device))
        dets = detector.post_process(dets, meta, args.scale)
        results = detector.merge_outputs([dets])
        boxes, scores, cats = [], [], []
        for j in range(1, 81):
            if len(results[j]):
                boxes.append(results[j][:, :4])
                scores.append(results[j][:, 4])
                cats.append(np.full(len(results[j]), COCO_IDS[j - 1]))
        if boxes:
            writer.add(to_records(img_info["id"], np.concatenate(boxes),
                                  np.concatenate(scores), np.concatenate(cats),
                                  args.target, max_dets))

        if img_info["id"] in sample and not args.flip:
            if args.target == "aitod":
                channels = list(AITOD_MAPPED_COCO_INDICES)
            else:
                channels = sorted(coco_index(c) for c in gt_classes.get(img_info["id"], ()))
            if channels:
                hm = output["hm"][0].detach().cpu().numpy()  # sigmoid applied in process()
                x0 = meta["s"][0] / 2 - meta["c"][0]
                y0 = meta["s"][1] / 2 - meta["c"][1]
                hm = crop_to_image(hm[channels], x0, y0, int(w * args.scale),
                                   int(h * args.scale), opt.down_ratio)
                save_internals(rec.path("internals"), img_info["id"], {"hm": hm},
                               {"hm": peaks_3x3(hm, args.min_peak)},
                               {"channels_coco_index": channels,
                                "stride_in_original_pixels": opt.down_ratio / args.scale,
                                "image_size": [w, h]})
        rec.progress(done)

    writer.close()
    rec.log(f"done: {writer.count} detections")
    rec.close()


if __name__ == "__main__":
    main()
