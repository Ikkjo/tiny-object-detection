"""Run a DETR-style detector trained on AI-TOD-v2 through its own evaluation.

Families:
  dome    Dome-DETR (github.com/RicePasteM/Dome-DETR): train.py --test-only
  dqdetr  DQ-DETR   (github.com/hoiliu-0801/DQ-DETR):  main_aitod.py --eval

The repository's own entry point runs unchanged: its config, transforms,
checkpoint loading, postprocessing and evaluator. Its printed AP is the
reproduction check against the published number (saved as repo_eval.txt).
The only addition is a wrapper around the evaluator's update(), which also
streams every image's detections into our predictions.json, so the run can
be scored with scripts/evaluation/evaluate.py (cocoapi-aitod) like every other model.
Both models already predict AI-TOD-v2 category ids (target "native"); their
ninth output slot is not a class and is dropped.

Neither model uses the ground truth to predict: Dome-DETR builds a density
map from the targets only for its training loss (DomeCriterion), and
DQ-DETR's denoising queries are training-only (prepare_for_cdn, training
flag); both choose their number of queries from predicted density/counts.

Usage (on the pod, in that family's environment):
  python scripts/inference/run_detr.py --family dome --model dome-detr-l \
      --code /workspace/code/Dome-DETR --config configs/dome/Dome-L-AITOD.yml \
      --weights /workspace/checkpoints/dome-detr-l/aitod-l-best.pth \
      --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json \
      --images /workspace/data/ai-tod-v2/images/test \
      --run aitod-test-repo-cfg --outputs /workspace/outputs
  python scripts/inference/run_detr.py --family dqdetr --model dq-detr-r50 \
      --code /workspace/code/DQ-DETR --config config/DQ_5scale.py \
      --weights /workspace/checkpoints/dq-detr-r50/dqdetr_best305.pth \
      --dq-root /workspace/data/aitod-dq ... (see --dq-root)
"""
import argparse
import contextlib
import datetime
import io
import json
import os
import runpy
import sys

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/
sys.path.insert(0, SCRIPTS)  # so that common/ imports

from common.predictions import to_records  # noqa: E402
from common.run_record import RunRecord, git_state, sha256_of  # noqa: E402

MAX_DETS = 1500  # what the AI-TOD evaluation counts per image


class Tee(io.TextIOBase):
    """Write to several streams (the console and repo_eval.txt)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def wrap_update(cls, record, writer, counter):
    """Make cls.update(predictions) also write our records."""
    original = cls.update

    def update(self, predictions):
        for image_id, pred in predictions.items():
            boxes = pred["boxes"].detach().cpu().numpy()
            scores = pred["scores"].detach().cpu().numpy()
            labels = pred["labels"].detach().cpu().numpy()
            counter["raw"] += len(scores)
            writer.add(to_records(int(image_id), boxes, scores, labels, "native", MAX_DETS))
            counter["images"] += 1
            record.progress(counter["images"])
        return original(self, predictions)

    cls.update = update


def dome_argv(args, run_dir):
    return ["train.py", "-c", args.config, "--test-only", "-r", args.weights,
            "--output-dir", os.path.join(run_dir, "repo_output"),
            "-u", f"val_dataloader.dataset.img_folder={args.images}",
            f"val_dataloader.dataset.ann_file={args.ann}"]


def dqdetr_argv(args, run_dir):
    # scripts/DQ_eval.sh, with our paths
    return ["main_aitod.py", "--output_dir", os.path.join(run_dir, "repo_output"),
            "-c", args.config, "--coco_path", args.dq_root,
            "--eval", "--resume", args.weights,
            "--options", "dn_scalar=100", "embed_init_tgt=False",
            "dn_label_coef=1.0", "dn_bbox_coef=1.0", "use_ema=False",
            "dn_box_noise_scale=1.0"]


def evaluator_classes(family):
    if family == "dome":
        from src.data.dataset.coco_eval_aitod import AitodCocoEvaluator
        from src.data.dataset.coco_eval_aitod_faster import AitodCocoFasterEvaluator
        return [AitodCocoEvaluator, AitodCocoFasterEvaluator]
    from datasets.coco_eval import CocoEvaluator
    return [CocoEvaluator]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--family", choices=["dome", "dqdetr"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--code", required=True, help="repository checkout")
    p.add_argument("--config", required=True, help="path inside the repository")
    p.add_argument("--weights", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--dq-root", help="dqdetr: folder with images/test and "
                   "annotations/aitodv2_test.json, the layout main_aitod.py expects")
    p.add_argument("--run", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.family == "dqdetr" and not args.dq_root:
        p.error("--dq-root is required for dqdetr")

    import torch

    with open(args.ann) as f:
        total = len(json.load(f)["images"])
    record = RunRecord(args.outputs, args.model, args.run, overwrite=args.overwrite)
    record.write_json("settings.json", {
        "family": args.family, "model": args.model, "config": args.config,
        "weights": args.weights, "weights_sha256": sha256_of(args.weights),
        "ann": args.ann, "images": args.images, "dq_root": args.dq_root,
        "target": "native", "max_dets": MAX_DETS,
        "settings": "the repository's own test config, unchanged",
        "code": git_state(args.code),
        "tiny_object_detection": git_state(os.path.dirname(SCRIPTS)),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    run_dir = record.dir
    writer = record.predictions_writer()
    counter = {"images": 0, "raw": 0}

    # cocoapi-aitod's accumulate() uses np.float, which numpy removed in 1.24;
    # DQ-DETR's environment needs a newer numpy, so the repo's evaluation
    # crashed after the last image (22 December 2026). np.float was an alias
    # of float, so restoring it changes nothing else.
    import numpy as np
    if "float" not in np.__dict__:
        np.float = float

    os.chdir(args.code)
    sys.path.insert(0, args.code)
    for cls in evaluator_classes(args.family):
        wrap_update(cls, record, writer, counter)
    sys.argv = dome_argv(args, run_dir) if args.family == "dome" else dqdetr_argv(args, run_dir)
    record.log("repo command: " + " ".join(sys.argv))
    record.start(total)
    try:
        with open(os.path.join(run_dir, "repo_eval.txt"), "w") as log_f:
            tee = Tee(sys.stdout, log_f)
            with contextlib.redirect_stdout(tee):
                runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        # Predictions are complete once the last image is through, even if
        # the repo's own evaluation fails afterwards: keep them.
        writer.close()
        record.log(f"done: {counter['images']} images, {writer.count} records kept "
                   f"of {counter['raw']} raw detections")
    if counter["images"] != total:
        record.log(f"WARNING: {counter['images']} images evaluated, expected {total}")
    record.close()


if __name__ == "__main__":
    main()
