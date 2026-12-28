# Dome-DETR-L: how to run

A DETR-style detector for tiny objects, trained on AI-TOD-v2 by its
authors; we run it with their weights, no training. Model details are in
[about.md](about.md) and our results in [results.md](results.md).

**Status:** run on AI-TOD-v2 test, 22 December 2026, on an RTX 4090 pod.
Reproduced the published number (34.7 AP).

Code: [RicePasteM/Dome-DETR](https://github.com/RicePasteM/Dome-DETR),
pinned at commit `2dde3bc`. Weights: `aitod-l-best.pth` from
[Hugging Face](https://huggingface.co/RicePasteM/Dome-DETR), linked from
that README. The weights are for academic research only (README); the code
is Apache-2.0.

## 1. Setup

`scripts/pod/setup_pod_groupb.sh dome` builds `env-dome` from the repository's
requirements (Python 3.11, PyTorch 2.4.0 + CUDA 12.4) and compiles its
deformable-attention op for the RTX 4090. It also installs
`faster-coco-eval-aitod`, the evaluator the repository uses, which our
`scripts/evaluation/evaluate.py --kind aitod-fast` uses too.

## 2. Test

The repository's own test command (`train.py -c <config> --test-only -r
<weights>`, from its README), run unchanged through `scripts/inference/run_detr.py`,
which only overrides the dataset paths and copies each batch's predictions
out of the repository's evaluator:

```bash
source /workspace/envs/env-dome/bin/activate
python scripts/inference/run_detr.py --family dome --model dome-detr-l \
    --code /workspace/code/Dome-DETR --config configs/dome/Dome-L-AITOD.yml \
    --weights /workspace/checkpoints/dome-detr-l/aitod-l-best.pth \
    --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json \
    --images /workspace/data/ai-tod-v2/images/test \
    --run aitod-test-repo-cfg --outputs /workspace/outputs
```

(`scripts/pod/run_groupb.sh dome` does the same and then scores the run.) The
repository's printed evaluation is saved as `repo_eval.txt` in the run
folder; our own scoring of `predictions.json` must give the same AP.

The model chooses between 300 and 1,500 queries per image from its predicted
object density, so there is no separate 1,500-detection run.
