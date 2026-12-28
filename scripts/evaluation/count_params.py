"""Count the parameters stored in a detector checkpoint.

Loads the checkpoint on the CPU, takes its weights (the first of the keys
"state_dict", "model", "ema"->"module", or the file itself if it is a plain
state dict) and sums the elements of every floating-point tensor whose name
isn't a batch-norm statistic (running_mean, running_var). So it counts
learned weights, without building the model. Prints millions per top-level
module (backbone, neck, head, ...) and the total.

The checkpoints are pickles from the model authors: torch.load runs with
weights_only=False because several hold config objects. Only use it on
files from a known source.

Usage (on the pod, in an environment that can unpickle the file):
  python scripts/evaluation/count_params.py /workspace/checkpoints/dome-detr-l/aitod-l-best.pth
"""
import argparse
import collections
import json

SKIP_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def weights_of(ckpt):
    for key in ("state_dict", "model"):
        if isinstance(ckpt.get(key), dict):
            return ckpt[key], key
    ema = ckpt.get("ema")
    if isinstance(ema, dict) and isinstance(ema.get("module"), dict):
        return ema["module"], "ema.module"
    return ckpt, "(file)"


def count(state_dict):
    import torch
    per_module = collections.Counter()
    for name, value in state_dict.items():
        if not torch.is_tensor(value) or not value.is_floating_point():
            continue
        if name.endswith(SKIP_SUFFIXES):
            continue
        parts = name.split(".")
        top = parts[1] if parts[0] == "module" and len(parts) > 1 else parts[0]
        per_module[top] += value.numel()
    return per_module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    import torch
    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch before 1.13 has no weights_only
        ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict, key = weights_of(ckpt)
    per_module = count(state_dict)
    out = {"checkpoint": args.checkpoint, "weights_key": key,
           "params_millions": round(sum(per_module.values()) / 1e6, 2),
           "per_module_millions": {k: round(v / 1e6, 2) for k, v in per_module.most_common()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
