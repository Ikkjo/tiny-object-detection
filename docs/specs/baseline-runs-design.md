# Design: inference baselines for point-based and assignment-rule detectors

Status: agreed in conversation on 20 December 2026; extended the same day
with group B (detectors trained on AI-TOD). Group B updated on 22 December
2026 (Dome-DETR added, RFLA dropped, see section 2). To be reviewed by the
team.
Implementation plan follows from this file.

## Goal

Run published weights, without any training, in two groups:

- **Group A, trained on COCO.** CenterNet (four backbones), CornerNet
  (Hourglass-104) and CenterNet Update (ResNet-50, FPN):
  1. on **COCO val 2017**, reproducing the published numbers to prove our
     setup is right;
  2. on **AI-TOD-v2 test**, zero-shot with COCO classes mapped to AI-TOD
     classes, as the first results of these models on that dataset.
- **Group B, trained on AI-TOD by their authors.** The point-based and
  assignment-rule tiny-object detectors that publish weights: TTFNet-GA
  (DarkNet-53 and MiT-B1), and DQ-DETR and Dome-DETR-L as the strongest
  published references. Run on **AI-TOD-v2 test**, reproducing
  their published numbers. These show what training for tiny objects buys
  over group A, and they are the starting points for improvements.

Every run is documented, and the results can be inspected image by image,
including the models' heatmaps, in an existing viewer (FiftyOne). We don't
build a UI of our own.

Out of scope here: training; methods without published weights (NWD-RKA:
its repositories say the models will be released "soon"
([NWD](https://github.com/jwwangchn/NWD),
[mmdet-aitod](https://github.com/Chasel-Tsui/mmdet-aitod)); HANet,
M-CenterNet and others, see
[centernet-follow-ups.md](../literature/centernet-follow-ups.md#6-point-based-tiny-object-methods-we-can-run-without-training));
SODA-D and VisDrone; changing settings live on a single image.

## 1. Environment

**Constraint.** The official CenterNet and CornerNet code target PyTorch
0.4.1 with CUDA 9. CUDA 9 supports GPUs up to Volta; Ampere and newer (RTX
3090/4090, A-series, the GPUs RunPod rents) need CUDA 11 or later. So the
official environment can't run on a rented GPU.

**Decision: one modern environment** (Python 3.10, PyTorch 2.x, CUDA 12),
on a RunPod pod:

- **CenterNet:** the official repository
  ([xingyizhou/CenterNet](https://github.com/xingyizhou/CenterNet)), cloned
  outside our repo, with the smallest patches needed for PyTorch 2.x. Its
  compiled DCNv2 extension is replaced by `torchvision.ops.deform_conv2d`
  (modulated deformable convolution, the same operation). The ResNet-18,
  ResNet-101 and DLA-34 models use it; Hourglass-104 doesn't. Fallback if
  the swap can't reproduce the published AP: a DCNv2 fork that builds on
  current PyTorch. Every patch is listed in the model's README.
- **CornerNet:** MMDetection 3.x with MMCV 2.x, which ship CornerNet
  Hourglass-104 weights and the corner pooling operation.
- **Scoring:** `pycocotools` for COCO; `cocoapi-aitod`
  ([AI-TOD repo](https://github.com/jwwangchn/AI-TOD)) for AI-TOD-v2, which
  adds the very tiny / tiny / small / medium bins.
- **Storage:** a RunPod network volume mounted at `/workspace`, holding
  datasets, weights and outputs, so a new pod starts without downloading
  again. Its price is shown to the user before it is created.
- **CenterNet Update:** MMDetection 3.x, the same environment as CornerNet.

**Group B needs older environments**, because each repository pins its own
MMDetection version: TTFNet-GA uses MMDetection 2.19 and PyTorch 1.10
([GaussianAssignment](https://github.com/zf020114/GaussianAssignment));
RFLA is its own MMDetection 2.x fork
([mmdet-rfla](https://github.com/Chasel-Tsui/mmdet-rfla)); DQ-DETR builds on
DINO with its own CUDA operators
([DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR)). Each gets its own
virtual environment on the network volume:

| Environment | For | Base |
|---|---|---|
| `env-modern` | CenterNet (ported), CornerNet, CenterNet Update | PyTorch 2.x, CUDA 12, MMDetection 3.x |
| `env-ga` | TTFNet-GA | Python 3.8, PyTorch 1.10.0 + CUDA 11.3, mmcv-full 1.5.0, the repo's MMDetection 2.19 (its README's versions) |
| `env-dqdetr` | DQ-DETR | the repo's `install.sh` (Python 3.10, PyTorch 2.4.0 + CUDA 12.4), numpy < 2 |
| `env-dome` | Dome-DETR | the repo's requirements (Python 3.11, PyTorch 2.4.0 + CUDA 12.4) |

GPU used: an **RTX 4090 (24 GB)** in RunPod's EU-RO-1, $0.89 per hour
(RunPod catalog, read 22 December 2026). `env-ga`'s PyTorch 1.10 has no
kernels built for the 4090 (sm_89) but runs its sm_86 ones; a 20-image check
gave sensible boxes before the full runs. Setup for group B:
`scripts/pod/setup_pod_groupb.sh`, which records every deviation from each
repository's install steps.
Version pins for each environment are worked out in the implementation plan
and written into each model's README.

- A setup script (`scripts/pod/setup_pod.sh`) builds the environments on a fresh
  pod and checks them (imports, GPU visible, one image through each model).

## 2. Runs

### Group A: trained on COCO

| Model | Weights | COCO val 2017 (must match) | AI-TOD-v2 test |
|---|---|---|---|
| CenterNet ResNet-18 (DCN) | official `ctdet_coco_resdcn18` | 28.1 AP no augmentation, 30.0 flip | 1× and 2× scale |
| CenterNet ResNet-101 (DCN) | official `ctdet_coco_resdcn101` | 34.6 / 36.2 | 1× and 2× |
| CenterNet DLA-34 | official `ctdet_coco_dla_2x` | 37.4 / 39.2 | 1× and 2× |
| CenterNet Hourglass-104 | official `ctdet_coco_hg` | 40.3 / 42.2 | 1× and 2× |
| CornerNet Hourglass-104 | MMDetection `cornernet_hourglass104_8xb6-210e-mstest_coco` | 41.2 (flip, as MMDetection reports) | 1× and 2× |
| CenterNet Update R-50 FPN | MMDetection `centernet-update_r50-caffe_fpn_ms-1x_coco` | 40.2 | 1× and 2× |

COCO numbers: [CenterNet model zoo](https://github.com/xingyizhou/CenterNet/blob/master/readme/MODEL_ZOO.md),
[MMDetection CornerNet](https://github.com/open-mmlab/mmdetection/tree/main/configs/cornernet),
[MMDetection CenterNet](https://github.com/open-mmlab/mmdetection/tree/main/configs/centernet).
"Match" means within 0.4 AP, the run-to-run variation the CenterNet model zoo
reports.

**COCO settings:** exactly the published test settings (CenterNet: the
commands in its `experiments/ctdet_coco_*.sh` scripts, i.e. `--keep_res`,
original size padded to a multiple of 32 or 128, top 100; CornerNet: MMDetection's test config, 100 detections,
soft-NMS).

**AI-TOD-v2 settings:**
- keep the original 800×800 size (CenterNet `--keep_res`; CornerNet's test
  padding already keeps it) and a 2× enlarged version, because COCO models
  learned objects around 56 px wide and AI-TOD-v2 objects are about 12 px.
  **1× is the baseline**: it is the setting published AI-TOD-v2 results
  use. **2× is a diagnostic**: it shows how much of the drop comes from
  object size alone (enlarging adds no detail, it only moves objects to
  sizes the network handles). Scoring is the same in both: boxes are mapped
  back to the original 800×800 pixels, so the size bins (very tiny, tiny,
  small, medium) are those of the original objects;
- keep up to 1,500 detections per image (CenterNet `--K 1500` plus its detector's own `max_per_image = 100`, which also has to change; CornerNet
  `max_per_img=1500` and more top-k corners), because the default 100 puts
  26% of test objects out of reach;
- no flip, to keep runs cheap; one extra flip run on the best model.

**Class mapping (COCO → AI-TOD-v2):**

| AI-TOD-v2 class (id) | COCO classes |
|---|---|
| vehicle (5) | car, bus, truck |
| ship (3) | boat |
| person (6) | person |
| airplane (0) | airplane |
| bridge (1), storage-tank (2), swimming-pool (4), wind-mill (7) | none: never predicted (2.1% of test objects) |

Detections of other COCO classes are dropped. Motorcycle is left out because
AI-TOD-v2's vehicle class is mostly cars and trucks seen from above (**to
check** on a sample in FiftyOne). Several COCO classes mapping to vehicle can
give two boxes for one object; we don't add NMS, and we record how often it
happens from FiftyOne's false-positive count. AI-TOD-v2 category ids start at
0, so the mapping is written explicitly in one file
(`scripts/common/classes.py`) with a unit test.

### Group B: trained on AI-TOD

| Model | Weights | Published result to match | Trained on |
|---|---|---|---|
| TTFNet-GA DarkNet-53 | `epoch_36.pth` ([Google Drive](https://drive.google.com/drive/folders/1S2LurXTQ_v2RK6rq6_ecFNbRRJ_nTsxg)) | 21.8 AP, AP_vt 10.3 | AI-TOD v1 train; the number is on the **val** split (see below) |
| TTFNet-MiTB1-GA | `iter_140000.pth` ([Google Drive](https://drive.google.com/drive/folders/1DgwdTGERFZnyOpVMiKEuOcjpnskggLw3)) | 24.2 AP, AP_vt 10.4 | same |
| DQ-DETR | `dqdetr_best305.pth` in `DQ_DETR_Checkpoints.zip` ([Google Drive](https://drive.google.com/drive/folders/1xX3VCn_y2aZUqrxgtu5qD-bYq2vH1uI3)) | 30.5 AP in its README (30.2 in the paper) | AI-TOD-v2 |
| Dome-DETR-L | `aitod-l-best.pth` ([Hugging Face](https://huggingface.co/RicePasteM/Dome-DETR)) | 34.7 AP in its README (34.6, AP_vt 19.0 in the paper) | AI-TOD-v2 |

Published numbers: [GaussianAssignment](https://github.com/zf020114/GaussianAssignment),
[DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR),
[Dome-DETR](https://github.com/RicePasteM/Dome-DETR) and its
[paper](https://arxiv.org/abs/2505.05741), Table 1. Dome-DETR's weights are
for academic research only (its README); its code is Apache-2.0.

**Dropped: RFLA** (Faster R-CNN and DetectoRS). Its only weights link, a
OneDrive folder in the
[mmdet-rfla README](https://github.com/Chasel-Tsui/mmdet-rfla), no longer
works, as its issues
[#37](https://github.com/Chasel-Tsui/mmdet-rfla/issues/37),
[#73](https://github.com/Chasel-Tsui/mmdet-rfla/issues/73),
[#75](https://github.com/Chasel-Tsui/mmdet-rfla/issues/75) and
[#76](https://github.com/Chasel-Tsui/mmdet-rfla/issues/76) report.
**Added: Dome-DETR-L**, the best AI-TOD-v2 result with released weights we
found (22 December 2026).

**Settings:** each repository's own test config, unchanged, except the
dataset paths and, for TTFNet-GA, keeping up to 1,500 detections per image
in a second run (its config keeps 300). DQ-DETR and Dome-DETR already choose
up to 1,500 queries per image from the predicted object count, so they get
no second run.

**Which AI-TOD version.** AI-TOD v1 and v2 share the same images and the same
train/test split; only the labels differ. A model trained on v1 has never
seen the test images, so testing it on v2 is fair, but its published number
is on v1 labels. So TTFNet-GA is scored on both, and the v2 score is the one
we compare.

The training logs shipped with the TTFNet-GA weights
(`20220225_153911.log`, `20220106_145732.log`) show it was trained on the
AI-TOD train split and evaluated on `instances_val2017.json`, 2,804 images,
which is the val split (AI-TOD: 11,214 train, 2,804 val, 14,018 test). The
DarkNet-53 log's last bbox mAP is 0.218, its published 21.8. The logs are
from January and February 2022; AI-TOD-v2 was published in June 2022
([arXiv 2206.13996](https://arxiv.org/abs/2206.13996)), so the labels are
v1. **Its published
numbers are therefore on v1 val, and no test-set number exists to
reproduce**; our v1 test score is the nearest check, not a match target.

**Bins.** All AI-TOD scoring uses `cocoapi-aitod`'s bins, as the published
numbers do. Large runs (millions of detections) are scored with
`faster-coco-eval-aitod`, the C++ evaluator Dome-DETR uses
(`scripts/evaluation/evaluate.py --kind aitod-fast`): on the CenterNet DLA-34 AI-TOD-v2
run it gave the same 19 numbers as `cocoapi-aitod` (largest difference
3e-17), in 2 minutes instead of over an hour.

### Runners

**One runner per code base**, our code, calling each repository's own
detector classes:
- `scripts/inference/run_centernet.py` (official `CtdetDetector`)
- `scripts/inference/run_mmdet.py` (MMDetection `init_detector`; works for CornerNet
  and CenterNet Update in MMDetection 3.x and, with the older API, for
  TTFNet-GA and RFLA in their 2.x forks; forward hooks on the heads for
  internals)
- `scripts/inference/run_mmdet2.py` (MMDetection 2.x API, for TTFNet-GA's fork; the
  3.x runner above can't load 2.x code)
- `scripts/inference/run_detr.py` (DQ-DETR's and Dome-DETR's own evaluation entry
  points, run unchanged; our code only copies each batch's predictions out
  of their evaluator, so their printed AP doubles as a check of ours)

Both take: model, weights, dataset (annotation file and image folder),
settings (scale, K, flip), run name. Each run writes to
`outputs/<model folder>/<run name>/`:

| File | Contents |
|---|---|
| `settings.json` | every setting, code commit, weights file and its checksum, GPU |
| `predictions.json` | detections in COCO result format (already mapped for AI-TOD-v2) |
| `scores.json` | the full COCO or AI-TOD evaluation output |
| `run.log` | progress: images done, images per second, time left, every 100 images |
| `internals/` | for the sample images only (below) |

**Internals for a fixed sample:** 50 images per dataset, chosen once with a
fixed seed, half of the AI-TOD-v2 ones from the densest images. For each:
- CenterNet: the heatmap of the classes that matter (the mapped ones on
  AI-TOD-v2; the image's ground-truth classes on COCO) and the peaks kept by
  the 3×3 max-pool;
- CornerNet: the top-left and bottom-right corner heatmaps and the kept
  corners;
- TTFNet-GA and CenterNet Update: their centre heatmaps, as for CenterNet;
- the other group B models: predictions only.

Saved as `.npz` (float16) plus a PNG per map for viewing.

## 3. Viewing: FiftyOne on the Mac

`scripts/evaluation/fiftyone_view.py` builds a FiftyOne dataset from a dataset's
annotation file and images, adds every run's `predictions.json` as its own
field, runs FiftyOne's COCO-style evaluation per run (each box marked as a
hit, false alarm or miss), and attaches the sample heatmaps as `Heatmap`
labels and the peaks as keypoints. Then it opens the FiftyOne app. FiftyOne's evaluation is only for browsing;
the numbers we report come from `scores.json`.

It runs on the Mac (predictions and sample internals are small; images are
copied once), so browsing costs nothing. It needs the dataset images locally.

## 4. Documentation

- New model folders (`README.md`, `about.md`, `results.md`) for
  `cornernet-hourglass104`, `ttfnet-ga-darknet53`, `ttfnet-ga-mitb1`,
  `detectors-r50-rfla` and `dq-detr-r50`, and an updated `README.md` in each
  existing folder we use (the CenterNet ones, `centernet-update-r50-fpn`,
  `faster-rcnn-r50-fpn-rfla`), with every command and
  a link to its source; our patches to the CenterNet code listed.
- One row per run in each model's `results.md`, with a link to the run folder
  name.
- `docs/baseline-runs.md`: pod setup, data layout, the class mapping, the
  run list and how to open runs in FiftyOne, plus a summary table of all
  results.

## 5. Checks

- **Reproduction** for every model: COCO for group A, the published AI-TOD
  number for group B (section 2). A miss stops that model's other runs until
  it's explained.
- **Unit tests** (`tests/`): the class mapping; box conversion from model
  output to COCO `[x, y, w, h]` in original image pixels, at 1× and 2× and
  with padding.
- **Visual check** of 10 AI-TOD-v2 images per model in FiftyOne before any
  AI-TOD-v2 number goes into the notes.

## 6. Downloads (each only with the user's OK)

| What | Size | Where from |
|---|---|---|
| COCO val 2017 images and annotations | ≈ 1 GB + 241 MB | cocodataset.org |
| AI-TOD-v2 annotations (test, trainval) | part of 270 MB for all four JSON files | [AI-TOD-v2 Google Drive](https://drive.google.com/drive/folders/1Er14atDO1cBraBD4DSFODZV1x7NHO_PY) |
| AI-TOD test images, and v1 annotations | **TBD** (full mirror with all images 25 GB) | DQ-DETR's prepared AI-TOD v1 and v2 ([Google Drive](https://drive.google.com/drive/folders/1CowS5BrujefWQxxlmOFfUuLOfUUm8w6U)); fallback: generate from xView (20.7 GB, registration) |
| CenterNet weights (4) | **TBD** sizes | Google Drive links in the model zoo |
| CornerNet, CenterNet Update weights | **TBD** sizes | download.openmmlab.com |
| TTFNet-GA weights (2) | 412 MB (DarkNet-53 `epoch_36.pth`; `epoch_24.pth` is in the same folder) + 165 MB (MiT-B1) | Google Drive, table above |
| DQ-DETR weights | 429 MB zip (`dqdetr_best305.pth`, 236 MB, inside) | Google Drive, table above |
| Dome-DETR-L weights | 137 MB | Hugging Face, table above |
| AI-TOD v1 test annotations (`aitod_test_v1_1.0.json`) | 205 MB | [AI-TOD Google Drive](https://github.com/jwwangchn/AI-TOD) |

The AI-TOD images come from xView (CC BY-NC-SA 4.0) and other datasets;
research use only, and they stay outside the repo.

## 7. Order of work

1. Mapping, box conversion and their unit tests (on the Mac).
2. Setup script and `env-modern`; one image through each group A model.
3. Group A: COCO runs, compare with published numbers; then AI-TOD-v2 runs.
4. Group B environments, one at a time; reproduce each published number,
   then the 1,500-detection runs.
5. FiftyOne viewer script; visual checks.
6. Documentation and results tables.
