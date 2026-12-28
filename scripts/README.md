# scripts/

Every number we computed ourselves comes from a script here. Each script's
docstring says what it does and how to run it. Run them from the repository
root, e.g. `python3 scripts/evaluation/evaluate.py --help`.

| Folder | What is in it |
|---|---|
| [`data_stats/`](data_stats/) | Statistics of the datasets, behind the numbers in `docs/datasets/` and `docs/literature/` |
| [`inference/`](inference/) | One runner per code base: runs a detector and writes `outputs/<model>/<run>/` |
| [`evaluation/`](evaluation/) | Scores runs, builds the results tables, counts parameters |
| [`common/`](common/) | Helpers the runners share (class mapping, result records, run folders); imported as `common`, tested in `tests/` |
| [`pod/`](pod/) | Setup and run scripts for the RunPod GPU pod; they expect our volume layout under `/workspace` |
| [`patches/`](patches/) | One-file fixes copied into third-party repositories by the `pod/` setup scripts |

## data_stats/

| Script | What it measures |
|---|---|
| `coco_size_stats.py` | Object size shares in any COCO-format annotation file |
| `aerial_size_stats.py` | Object sizes, density and image resolution for aerial datasets (AI-TOD, VisDrone, DOTA, xView, SODA-A) |
| `detection_cap_stats.py` | How many objects a detector can never find because it keeps too few boxes per image |
| `centernet_target_geometry.py` | What CenterNet's output stride, heatmap target and 3×3 peak finding do to tiny objects |
| `aitod_source_overlap.py` | Which AI-TOD-v2 images are cut from VisDrone images, and from which split |

## inference/

| Script | Models | Code base |
|---|---|---|
| `run_centernet.py` | CenterNet (ResNet-18, ResNet-101, DLA-34, Hourglass-104) | official CenterNet repo |
| `run_mmdet.py` | CornerNet, CenterNet Update | MMDetection 3.x |
| `run_mmdet2.py` | TTFNet-GA (DarkNet-53, MiT-B1) | Gaussian Assignment fork of MMDetection 2.19 |
| `run_detr.py` | DQ-DETR, Dome-DETR | each repository's own evaluation code |

## evaluation/

| Script | What it does |
|---|---|
| `evaluate.py` | Scores a run's `predictions.json` (COCO or AI-TOD metrics, per class, per detection limit) |
| `collect_scores.py` | Prints the results tables from the runs' `scores.json` files |
| `count_params.py` | Counts a checkpoint's parameters |

## pod/

| Script | What it does |
|---|---|
| `setup_pod.sh` | Builds the environment for CenterNet, CornerNet and CenterNet Update |
| `setup_pod_groupb.sh` | Builds the environments for Dome-DETR, DQ-DETR and TTFNet-GA |
| `run_groupb.sh` | Runs and scores every model trained on AI-TOD (group B) |

How the runs were made, end to end: [`docs/baseline-runs.md`](../docs/baseline-runs.md).
