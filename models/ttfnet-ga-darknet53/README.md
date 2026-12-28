# TTFNet-GA with DarkNet-53: how to run

TTFNet (a CenterNet-family detector) trained on AI-TOD with Gaussian
assignment, run with its authors' weights; no training. Model details are in
[about.md](about.md) and our results in [results.md](results.md).

**Status:** run on AI-TOD-v2 test and AI-TOD v1 test, 22 December 2026, on
an RTX 4090 pod.

Code: the authors' MMDetection 2.19 fork,
[zf020114/GaussianAssignment](https://github.com/zf020114/GaussianAssignment),
pinned at commit `00f2aec`. Weights and config:
[Google Drive](https://drive.google.com/drive/folders/1S2LurXTQ_v2RK6rq6_ecFNbRRJ_nTsxg),
linked from that README.

## 1. Setup

The fork's README asks for PyTorch 1.10.0, numpy 1.21.2 and mmcv-full
1.3.17 or later. `scripts/pod/setup_pod_groupb.sh ga` builds `env-ga` on the pod
(Python 3.8, PyTorch 1.10.0 + CUDA 11.3, mmcv-full 1.5.0). Where it departs
from the README, and why, is written in the script:

- the fork is put on the Python path instead of `pip install -e .`, because
  that builds a rotated-box CUDA op that needs a CUDA 11 compiler (the pod
  has 12.1). TTFNet-GA doesn't use rotated boxes;
  [`scripts/patches/ga_mmdet_ops_init.py`](../../scripts/patches/ga_mmdet_ops_init.py)
  makes those two ops optional;
- IPython, scipy and shapely are installed, because the fork imports them at
  load time but doesn't list them.

PyTorch 1.10 has no kernels built for the RTX 4090 (sm_89) and runs its
sm_86 ones.

## 2. Data

AI-TOD-v2 test images and `aitodv2_test.json`, and the AI-TOD v1 test
annotations `aitod_test_v1_1.0.json` (same images), on the pod volume under
`/workspace/data/ai-tod-v2/`. The fork's config points at the authors' own
paths; `scripts/inference/run_mmdet2.py` overrides `ann_file` and `img_prefix`.

## 3. Test

`scripts/pod/run_groupb.sh ga-darknet53` runs `scripts/inference/run_mmdet2.py` three
times with the config shipped with the weights
(`ttfnet_darknet53_aitod_iou_mask_ban_alpha1.0a0.1_2x.py`) and `epoch_36.pth`:

| Run | Annotations | Detections per image |
|---|---|---|
| `aitod-test-repo-cfg` | AI-TOD-v2 test | the config's 300 |
| `aitod-test-k1500` | AI-TOD-v2 test | 1,500 (`--K 1500`, and `nms_pre` 3,000) |
| `aitodv1-test-repo-cfg` | AI-TOD v1 test | the config's 300 |

```bash
source /workspace/envs/env-ga/bin/activate
python scripts/inference/run_mmdet2.py --model ttfnet-ga-darknet53 \
    --code /workspace/code/GaussianAssignment \
    --config /workspace/checkpoints/ttfnet-ga-darknet53/ttfnet_darknet53_aitod_iou_mask_ban_alpha1.0a0.1_2x.py \
    --weights /workspace/checkpoints/ttfnet-ga-darknet53/epoch_36.pth \
    --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json \
    --images /workspace/data/ai-tod-v2/images/test \
    --run aitod-test-repo-cfg --outputs /workspace/outputs
```

Score with `scripts/evaluation/evaluate.py --kind aitod-fast` against the matching
annotation file.

**There is no published test-set number to match.** The published 21.8 AP
is on the v1 val split (see [about.md](about.md)), and we don't have the
val images.
