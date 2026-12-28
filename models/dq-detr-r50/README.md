# DQ-DETR with ResNet-50: how to run

A DETR-style detector for tiny objects, trained on AI-TOD-v2 by its
authors; we run it with their weights, no training. Model details are in
[about.md](about.md) and our results in [results.md](results.md).

**Status:** run on AI-TOD-v2 test, 22 December 2026, on an RTX 4090 pod.

Code: [hoiliu-0801/DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR),
pinned at commit `c524679`. Weights: `dqdetr_best305.pth` inside
`DQ_DETR_Checkpoints.zip`
([Google Drive](https://drive.google.com/drive/folders/1xX3VCn_y2aZUqrxgtu5qD-bYq2vH1uI3),
linked from that README).

## 1. Setup

`scripts/pod/setup_pod_groupb.sh dqdetr` follows the repository's `install.sh`
(Python 3.10, PyTorch 2.4.0 + CUDA 12.4, Cython 0.29.36, its requirements,
cocoapi-aitod, then its deformable-attention op). Departures, written in
the script: numpy is kept below 2, because with numpy 2.2.6 cocoapi-aitod
failed to import ("numpy.dtype size changed"); and the op's own `test.py` gradient check for
2,048+ channels is skipped, because it needs more than the 4090's 24 GB
(the forward checks pass).

The model builder downloads torchvision's ImageNet ResNet-50 weights
(97.8 MB) before loading the checkpoint, which replaces them.

## 2. Test

The repository's own evaluation command (`main_aitod.py --eval`, with the
options from its README), run unchanged through `scripts/inference/run_detr.py`:

```bash
source /workspace/envs/env-dqdetr/bin/activate
python scripts/inference/run_detr.py --family dqdetr --model dq-detr-r50 \
    --code /workspace/code/DQ-DETR --config config/DQ_5scale.py \
    --weights /workspace/checkpoints/dq-detr-r50/dqdetr_best305.pth \
    --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json \
    --images /workspace/data/ai-tod-v2/images/test \
    --dq-root /workspace/data/aitod-dq \
    --run aitod-test-repo-cfg --outputs /workspace/outputs
```

`main_aitod.py` expects `<root>/images/<split>/` and
`<root>/annotations/aitodv2_<split>.json`, and builds the trainval set even
with `--eval`; `scripts/pod/run_groupb.sh dqdetr` makes that layout with links
to the test files (the trainval set is never used). The repository's printed
evaluation is saved as `repo_eval.txt`.

The model picks 300, 500, 900 or 1,500 queries per image from its predicted
object count, so there is no separate 1,500-detection run.
