# Baseline runs: how they were run, and the results

Inference only, no training: published weights run on COCO val 2017 and
AI-TOD-v2 test. The design and the reasons for each choice are in
[specs/baseline-runs-design.md](specs/baseline-runs-design.md); each model's
own page is in [`models/`](../models/). Runs were made on 20–22 December
2026.

## 1. Where it ran

A RunPod pod with an RTX 4090 (24 GB) in EU-RO-1 and an 80 GB network
volume mounted at `/workspace`, which holds the environments, code
checkouts, data, weights and outputs, so a new pod starts without
downloading again. The pod's container memory limit is 83 GB, although
`free` reports the host's 251 GB; scoring runs with millions of detections
in parallel hit it.

| Path on the volume | Contents |
|---|---|
| `envs/env-modern` | CenterNet (official code, ported), CornerNet and CenterNet Update (MMDetection 3.3), our scoring; built by [`scripts/pod/setup_pod.sh`](../scripts/pod/setup_pod.sh) |
| `envs/env-ga`, `env-dqdetr`, `env-dome` | TTFNet-GA, DQ-DETR, Dome-DETR; built by [`scripts/pod/setup_pod_groupb.sh`](../scripts/pod/setup_pod_groupb.sh) |
| `code/` | the model repositories, each at a pinned commit (in the setup scripts), and this repo |
| `data/coco/` | val2017 images and `instances_val2017.json` |
| `data/ai-tod-v2/` | the 14,018 test images, `aitodv2_test.json`, and the v1 test labels `aitod_test_v1_1.0.json` |
| `checkpoints/<model>/` | the published weights (sources in each model's README) |
| `outputs/<model>/<run>/` | one folder per run (below) |

## 2. What a run writes

| File | Contents |
|---|---|
| `settings.json` | every setting, the weights file and its SHA-256, the code commits, GPU and library versions |
| `predictions.json` | detections in COCO result format, up to 1,500 per image, with AI-TOD-v2 class ids |
| `run.log` | progress every 100 images: images done, images per second, time left |
| `scores.json`, `scores.txt` | [`scripts/evaluation/evaluate.py`](../scripts/evaluation/evaluate.py) output: the 12 COCO or 19 AI-TOD numbers, AP per class, the printed summary |
| `scores-mapped.json` | group A only: the same over the 4 AI-TOD-v2 classes a COCO model can predict |
| `repo_eval.txt` | DQ-DETR and Dome-DETR only: their own repository's printed evaluation |
| `internals/` | group A only: heatmaps and peaks for a fixed sample of 50 images |

## 3. Runners

| Script | For |
|---|---|
| [`run_centernet.py`](../scripts/inference/run_centernet.py) | CenterNet, official code (`CtdetDetector`) |
| [`run_mmdet.py`](../scripts/inference/run_mmdet.py) | CornerNet, CenterNet Update (MMDetection 3.x) |
| [`run_mmdet2.py`](../scripts/inference/run_mmdet2.py) | TTFNet-GA (its MMDetection 2.19 fork) |
| [`run_detr.py`](../scripts/inference/run_detr.py) | DQ-DETR, Dome-DETR, through their own evaluation entry points |
| [`run_groupb.sh`](../scripts/pod/run_groupb.sh) | all group B runs in order |

Scoring: [`evaluate.py`](../scripts/evaluation/evaluate.py) with `--kind coco`
(pycocotools), `aitod` (cocoapi-aitod, which published AI-TOD-v2 results
use) or `aitod-fast` (faster-coco-eval-aitod, the same numbers in minutes;
checked on the CenterNet DLA-34 run, largest difference 3e-17). Tables:
[`collect_scores.py`](../scripts/evaluation/collect_scores.py). Parameter counts:
[`count_params.py`](../scripts/evaluation/count_params.py).

## 4. Class mapping for COCO models on AI-TOD-v2

| AI-TOD-v2 class (id) | COCO classes |
|---|---|
| airplane (0) | airplane |
| ship (3) | boat |
| vehicle (5) | car, bus, truck |
| person (6) | person |
| bridge (1), storage-tank (2), swimming-pool (4), wind-mill (7) | none; never predicted (2.0% of test objects) |

In [`scripts/common/classes.py`](../scripts/common/classes.py), with
unit tests. Group B models predict AI-TOD classes directly.

## 5. The runs

| Model | COCO val 2017 | AI-TOD-v2 test |
|---|---|---|
| CenterNet ResNet-18, ResNet-101, Hourglass-104 | `coco-val` | `aitod-test-1x-k1500` |
| CenterNet DLA-34 | `coco-val`, `coco-val-flip` | `aitod-test-1x-k1500` |
| CornerNet Hourglass-104 | `coco-val`, `coco-val-flip` (MMDetection's `tools/test.py`) | `aitod-test-1x-k1500` |
| CenterNet Update R-50 | `coco-val` | `aitod-test-1x-k1500` |
| Dome-DETR-L, DQ-DETR | — | `aitod-test-repo-cfg` |
| TTFNet-GA DarkNet-53, MiT-B1 | — | `aitod-test-repo-cfg`, `aitod-test-k1500`, and `aitodv1-test-repo-cfg` on the v1 test labels |

`1x` is the original 800×800 size, `k1500` keeps up to 1,500 detections
per image, `repo-cfg` is the repository's own test config. The `smoke-*`
runs are short checks and aren't reported.

## 6. Results

The tables are rebuilt from the run folders with:

```bash
python3 scripts/evaluation/collect_scores.py /workspace/outputs --kind coco --runs coco-val coco-val-flip
python3 scripts/evaluation/collect_scores.py /workspace/outputs --kind aitod
python3 scripts/evaluation/collect_scores.py /workspace/outputs --kind aitod --scores-file scores-mapped.json
python3 scripts/evaluation/collect_scores.py /workspace/outputs --per-class
```

They are in each model's `results.md` and summed up, with what they mean,
in [reports/tiny-object-baselines.md](reports/tiny-object-baselines.md).
