# Dome-DETR-L

A DETR-style detector for tiny objects with density-guided query and
feature manipulation ([aerial-papers.md](../../docs/literature/aerial-papers.md)):
it predicts object density and chooses from it how many queries to use. It is the best AI-TOD-v2 result with
released weights that we found, and our strongest reference. How to run it:
[README.md](README.md).

## Links

- **Paper:** Hu et al., *Dome-DETR: DETR with Density-Oriented
  Feature-Query Manipulation for Efficient Tiny Object Detection*, ACM MM
  2025 — <https://arxiv.org/abs/2505.05741>
- **Code:** <https://github.com/RicePasteM/Dome-DETR> (Apache-2.0)
- **Weights:** <https://huggingface.co/RicePasteM/Dome-DETR> (academic
  research only, per the README)

## Properties

| Property | Value | Source |
|---|---|---|
| Parameters / FLOPs | 33.4 M / 358.7 GFLOPs (L); our count of the released checkpoint is 34.03 M (difference **TBD**) | [README](https://github.com/RicePasteM/Dome-DETR); [`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py) |
| Queries per image | 300 to 1,500, from the predicted density | config `Dome-L-AITOD.yml` (`min_num_select`, `max_num_select`) |
| Sizes | S, M, L; L is the one we run | README |

## Published results

| Dataset | Result | Source |
|---|---|---|
| AI-TOD-v2 test | L: 34.6 AP, 19.0 AP_vt | [paper](https://arxiv.org/abs/2505.05741), Table 1 |
| AI-TOD-v2 test | L: 34.7 AP; M: 34.0; S: 32.1 (13.2 M parameters) | [README](https://github.com/RicePasteM/Dome-DETR) |

## Strengths and weaknesses

**Strengths:** the highest AI-TOD-v2 AP we can run, including on very tiny
objects (19.0 AP_vt in the paper). Its density prediction is a map over the
image, close to the heatmaps point-based detectors are built on.

**Weaknesses:** heavy (358.7 GFLOPs for L); weights are for academic
research only.
