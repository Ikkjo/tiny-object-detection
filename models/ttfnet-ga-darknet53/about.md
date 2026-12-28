# TTFNet-GA with DarkNet-53

TTFNet is a CenterNet-family detector: it predicts a centre heatmap at one
output resolution, with Gaussian targets. Gaussian assignment (GA) changes
how training picks positive samples: boxes are modelled as 2-D Gaussians,
and positives are chosen by a threshold on that Gaussian, so tiny objects
get more of them. It is the closest point-based detector to CenterNet with
released AI-TOD weights. How to run it: [README.md](README.md).

## Links

- **Paper:** Zhang et al., *Label Assignment Matters: A Gaussian Assignment
  Strategy for Tiny Object Detection*, TGRS 2024 —
  <https://doi.org/10.1109/tgrs.2024.3430071>
- **Code and weights:** <https://github.com/zf020114/GaussianAssignment>

## Properties

| Property | Value | Source |
|---|---|---|
| Parameters / FLOPs | 51.46 M counted in the checkpoint (backbone 40.58, head 10.88); FLOPs **TBD** | our count, [`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py) |
| Input | 800×800, aspect ratio not kept | config shipped with the weights |
| Test settings | top 1,000 before NMS, score threshold 0.01, NMS IoU 0.65, 300 detections per image | same config, `test_cfg` |
| Training | AI-TOD **train** split; 36 epochs, 1,013 iterations each, fine-tuned from an earlier 36-epoch checkpoint (`load_from`) | training log `20220225_153911.log`, shipped with the weights |

## Published results

| Dataset | Result | Source |
|---|---|---|
| AI-TOD (v1) **val** | 21.8 AP, 10.3 AP_vt | [README](https://github.com/zf020114/GaussianAssignment); the training log's last bbox mAP is 0.218 |
| AI-TOD-v2 test | None | — |

**Which split and version.** The training log evaluates on
`instances_val2017.json`, which has 2,804 images: AI-TOD's val split
(train 11,214, val 2,804, test 14,018, see
[aerial-dataset.md](../../docs/datasets/aerial-dataset.md)). The log is from
February 2022 and AI-TOD-v2 was published in June 2022
([arXiv 2206.13996](https://arxiv.org/abs/2206.13996)), so the labels are
v1. The log's 0.218 is AP at up to **100 detections per image**
(`20220225_153911.log`, line 1871: `maxDets=100`), while the AI-TOD
evaluator's headline AP uses 1,500. So the published number is on v1 val at
100 detections; our v1 and v2 test scores are not a reproduction of it,
only the nearest check ([results.md](results.md) gives both limits).

## Strengths and weaknesses

**Strengths:** a point-based detector trained for tiny objects, with
weights; the closest thing to "CenterNet trained on AI-TOD" that exists.

**Weaknesses:** trained on v1 labels, evaluated on val, so no published
AI-TOD-v2 test number. Old code base (MMDetection 2.19, PyTorch 1.10).
