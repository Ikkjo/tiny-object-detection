# DQ-DETR with ResNet-50

DINO-based DETR with a counting module: it estimates how many objects an
image has and sets the number and position of queries from that. Its
motivation is that some AI-TOD-v2 images have over 1,500 objects and others
under 10, so a fixed query count fails
([aerial-papers.md](../../docs/literature/aerial-papers.md)). How to run
it: [README.md](README.md).

## Links

- **Paper:** Huang et al., *DQ-DETR: DETR with Dynamic Query for Tiny
  Object Detection*, ECCV 2024 — <https://arxiv.org/abs/2404.03507>
- **Code and weights:** <https://github.com/hoiliu-0801/DQ-DETR>

## Properties

| Property | Value | Source |
|---|---|---|
| Parameters / FLOPs | 60.46 M counted in the checkpoint (backbone 23.51, transformer 30.42); FLOPs **TBD** | our count, [`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py) |
| Queries per image | 300, 500, 900 or 1,500, from the predicted count | `dynamic_query_list` in the repository's config |

## Published results

| Dataset | Result | Source |
|---|---|---|
| AI-TOD-v2 test | 30.2 AP | [paper](https://arxiv.org/abs/2404.03507) |
| AI-TOD-v2 test | 30.5 AP (`dqdetr_best305.pth`) | [README](https://github.com/hoiliu-0801/DQ-DETR) |

## Strengths and weaknesses

**Strengths:** above 30 AP on AI-TOD-v2, with released weights; adapts the
number of queries to crowded images.

**Weaknesses:** below Dome-DETR-L (34.7 AP on the same test set).
