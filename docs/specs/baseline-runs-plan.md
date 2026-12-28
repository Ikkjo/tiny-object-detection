# Baseline runs, part 1 (group A) — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run CenterNet (4 backbones), CornerNet (Hourglass-104) and CenterNet Update (R-50 FPN) with their published COCO weights on COCO val 2017 (reproduction) and AI-TOD-v2 test (zero-shot), saving predictions, scores and sample heatmaps, and browse them in FiftyOne.

**Architecture:** Small tested helpers in `scripts/common/` (class mapping, result records, heatmap cropping, run folders, config adapters) are written and unit-tested on the Mac. Two thin runners call the official detector code: `scripts/inference/run_centernet.py` (official CenterNet repo, DCNv2 swapped for torchvision) and `scripts/inference/run_mmdet.py` (MMDetection 3.x). They run on one RunPod A40 pod with a network volume. `scripts/evaluation/evaluate.py` scores runs; `scripts/evaluation/fiftyone_view.py` shows them on the Mac.

**Tech Stack:** Python 3.10 (pod) / 3.11 (Mac), PyTorch 2.1.2 + CUDA 12.1, torchvision 0.16.2, MMEngine 0.10.4, MMCV 2.1.0, MMDetection 3.3.0, pycocotools, aitodpycocotools, FiftyOne, pytest, uv.

**Spec:** [baseline-runs-design.md](baseline-runs-design.md). **Part 2** (group B: TTFNet-GA, RFLA, DQ-DETR, each in its own older environment) gets its own plan once part 1 has run, because its environment pins depend on what we learn here.

**Rules that apply to every task** (from `CLAUDE.md`):
- Work on branch `feat/baseline-runs`, never on `main`.
- **Commit steps:** show the diff (`git diff --stat` and the new files) to the user and commit only after their explicit go-ahead. Never push without it.
- **Download steps and RunPod steps** need the user's explicit OK, with sizes (downloads) or the hourly price (RunPod) stated first.
- Datasets, weights and outputs never go into git (`data/`, `checkpoints/`, `outputs/` are ignored).

---

## Review fixes (20 December 2026)

Tasks 0–11 were carried out, then reviewed against the upstream code
(CenterNet 4c50fd3, MMDetection v3.3.0, MMCV v2.1.0, torchvision v0.16.2,
cocoapi-aitod). The code in the repo is the reference from here on; it
differs from the code blocks below in these places:

- `run_centernet.py`: adds CenterNet's `src/` to the path (its
  `detectors/exdet.py` imports `_init_paths`, which lives there; without it
  every CenterNet run crashed on import); uses the exact COCO mean and std of
  the official test.py instead of the rounded ones from `opts()`; fails if
  the checkpoint doesn't match the model (CenterNet's own loader only
  prints a warning).
- `run_mmdet.py`: CornerNet's head keeps at most 1,000 corner pairs before
  soft-NMS (`num_dets`, not in test_cfg), which capped it below K=1,500; the
  runner now sets `num_dets = max(1000, 2K)` and records it. The heatmap
  stride is computed from the input and map sizes (CornerNet's input isn't a
  multiple of 4). The run folder is checked before the model loads.
- Both runners stream predictions to disk (`PredictionsWriter` in
  `run_record.py`, 2 new tests) instead of holding millions of records in
  memory.
- `setup_pod.sh` / `requirements-pod.txt`: everything is installed in one
  resolver call (separate calls left numpy 1.23 next to an OpenCV built for
  numpy 2); `opencv-python` (which mmengine requires) replaces the headless
  build, with libGL installed; cocoapi-aitod is pinned and built with
  `--no-build-isolation` (its setup.py imports numpy); `uv pip check` added;
  the checks now import the detector factory and build all four CenterNet
  models, which also caches their ImageNet weights; `/workspace/env.sh`
  activates the environment and sets `TORCH_HOME`.

First pod run (20 December 2026, RTX 4090 in EU-RO-1, image
`runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04`): two more setup
fixes. `--no-build-isolation` needs setuptools and wheel in the environment
(now in `requirements-pod.txt`). cocoapi-aitod's `_mask.pyx` names
`../common/maskApi.c` in a `# distutils: sources` line that Cython 3 adds
to setup.py's own `common/maskApi.c`, so the C file was compiled twice and
linking failed; `setup_pod.sh` now clones cocoapi-aitod, deletes those
lines and installs from the clone. With both fixes the setup ends with
`torch 2.1.2+cu121 cuda True NVIDIA GeForce RTX 4090`, `mmcv 2.1.0 mmdet
3.3.0`, `aitodpycocotools ok`, the CenterNet models built and `40 passed`.
The pod's disk writes at roughly 30 MB/s, so installing the environment
takes about 5 minutes. A network volume needs at least $5 of account
credit to create.

Use `source /workspace/env.sh` wherever the steps below say
`source /workspace/envs/env-modern/bin/activate`. The test count is now
39 passed, 1 skipped on the Mac and 40 passed on the pod.

Two cautions for the pod steps:
- Scoring a K=1,500 AI-TOD-v2 run loads all its records into
  `aitodpycocotools`; check the pod's RAM (`free -g`) before Task 15 and
  watch memory during the first scoring.
- CenterNet's official test.py rounds scores to 2 decimals; we keep 5. The
  effect on AP is expected to be negligible *(est.)*.

---

## File structure

| File | Responsibility |
|---|---|
| `requirements-mac.txt` | Mac environment for tests and FiftyOne |
| `requirements-pod.txt` | Pod environment (`env-modern`), everything except torch and MMCV |
| `pytest.ini` | Test discovery |
| `tests/conftest.py` | Puts `scripts/` on the import path |
| `scripts/common/__init__.py` | Package marker |
| `scripts/common/classes.py` | COCO ids, AI-TOD-v2 ids, the mapping |
| `scripts/common/predictions.py` | Detector boxes → COCO result records |
| `scripts/common/heatmaps.py` | Crop heatmaps to the image, find 3×3 peaks, save internals |
| `scripts/common/sample.py` | The fixed sample of images that get internals |
| `scripts/common/run_record.py` | Run folder, settings, progress log, checksums |
| `scripts/common/mmdet_cfg.py` | Adapt MMDetection test pipeline and test_cfg |
| `scripts/evaluation/evaluate.py` | Score predictions with pycocotools or cocoapi-aitod |
| `scripts/patches/centernet_dcn_v2.py` | Drop-in DCN module for the CenterNet repo |
| `scripts/inference/run_centernet.py` | Runner for the official CenterNet code |
| `scripts/inference/run_mmdet.py` | Runner for MMDetection 3.x models |
| `scripts/pod/setup_pod.sh` | Builds `env-modern` and the CenterNet checkout on the pod |
| `scripts/evaluation/fiftyone_view.py` | Loads runs into FiftyOne on the Mac |
| `tests/test_*.py` | One test file per helper module |
| `docs/baseline-runs.md` | How to run everything, and the results summary |
| `models/<model>/` | README, about, results per model |

Paths on the pod (network volume at `/workspace`):

```
/workspace/code/tiny-object-detection   our repo (cloned)
/workspace/code/CenterNet               official CenterNet at commit 4c50fd3
/workspace/envs/env-modern              Python environment
/workspace/data/coco/{val2017,annotations}
/workspace/data/ai-tod-v2/{images/test,annotations}
/workspace/checkpoints/<model>/         weights
/workspace/outputs/<model>/<run>/       run folders
```

---

### Task 0: Branch and Mac environment

**Files:**
- Create: `requirements-mac.txt`, `pytest.ini`, `tests/conftest.py`, `scripts/common/__init__.py`

- [ ] **Step 1: Create the branch** (the uncommitted notes and spec come along)

```bash
cd /Users/markomrdja/Documents/computer-vision/tiny-object-detection
git switch -c feat/baseline-runs
```

- [ ] **Step 2: Write `requirements-mac.txt`**

```
numpy==1.26.4
pytest==8.3.3
pycocotools==2.0.8
opencv-python-headless==4.10.0.84
torch==2.1.2
torchvision==0.16.2
fiftyone==1.0.1
```

- [ ] **Step 3: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
addopts = -q
```

- [ ] **Step 4: Write `tests/conftest.py`**

```python
"""Make the helpers in scripts/ importable from the tests."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
```

- [ ] **Step 5: Write `scripts/common/__init__.py`**

```python
"""Helpers shared by the baseline runners (see docs/specs/baseline-runs-design.md)."""
```

- [ ] **Step 6: Create the environment and check pytest runs**

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements-mac.txt
.venv/bin/python -m pytest
```

Expected: `no tests ran` (exit code 5). That is fine at this point.

- [ ] **Step 7: Commit (after the user's go-ahead)**

```bash
git add requirements-mac.txt pytest.ini tests/conftest.py scripts/common/__init__.py
git commit -m "feat: test setup for baseline runs"
```

---

### Task 1: Class ids and the COCO → AI-TOD-v2 mapping

**Files:**
- Create: `scripts/common/classes.py`
- Test: `tests/test_classes.py`

- [ ] **Step 1: Write the failing test**

```python
from common.classes import (AITOD_MAPPED_COCO_INDICES, COCO_IDS, aitod_id,
                               coco_id, coco_index)


def test_coco_ids_are_the_80_sorted_ids():
    assert len(COCO_IDS) == 80
    assert list(COCO_IDS) == sorted(set(COCO_IDS))
    assert coco_id(0) == 1      # person
    assert coco_id(79) == 90    # toothbrush


def test_coco_index_is_inverse_of_coco_id():
    for i in range(80):
        assert coco_index(coco_id(i)) == i


def test_mapping_to_aitod():
    assert aitod_id(1) == 6     # person -> person
    assert aitod_id(3) == 5     # car -> vehicle
    assert aitod_id(6) == 5     # bus -> vehicle
    assert aitod_id(8) == 5     # truck -> vehicle
    assert aitod_id(9) == 3     # boat -> ship
    assert aitod_id(5) == 0     # airplane -> airplane
    assert aitod_id(4) is None  # motorcycle: left out
    assert aitod_id(17) is None # cat


def test_mapped_indices():
    assert AITOD_MAPPED_COCO_INDICES == (0, 2, 4, 5, 7, 8)
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_classes.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.classes'`

- [ ] **Step 3: Write `scripts/common/classes.py`**

```python
"""Class ids for COCO and AI-TOD-v2, and the COCO -> AI-TOD-v2 mapping.

COCO detectors output 80 contiguous class indices (0-79). COCO_IDS turns an
index into the COCO category id. The order is the sorted list of COCO ids,
the same as CenterNet's `_valid_ids` and MMDetection's COCO class order.

AI-TOD-v2 ids, from its annotation files: airplane 0, bridge 1,
storage-tank 2, ship 3, swimming-pool 4, vehicle 5, person 6, wind-mill 7.
The mapping is decided in docs/specs/baseline-runs-design.md (section 2).
"""

COCO_IDS = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)

# COCO category id -> AI-TOD-v2 category id
COCO_TO_AITOD = {
    1: 6,  # person -> person
    3: 5,  # car -> vehicle
    5: 0,  # airplane -> airplane
    6: 5,  # bus -> vehicle
    8: 5,  # truck -> vehicle
    9: 3,  # boat -> ship
}


def coco_id(index):
    """COCO category id of contiguous class index 0-79."""
    return COCO_IDS[index]


def coco_index(category_id):
    """Contiguous class index 0-79 of a COCO category id."""
    return COCO_IDS.index(category_id)


def aitod_id(coco_category_id):
    """AI-TOD-v2 id for a COCO category id, or None if it has none."""
    return COCO_TO_AITOD.get(coco_category_id)


AITOD_MAPPED_COCO_INDICES = tuple(sorted(coco_index(c) for c in COCO_TO_AITOD))
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_classes.py`
Expected: `4 passed`

- [ ] **Step 5: Commit (after the user's go-ahead)**

```bash
git add scripts/common/classes.py tests/test_classes.py
git commit -m "feat: COCO to AI-TOD-v2 class mapping"
```

---

### Task 2: Result records

**Files:**
- Create: `scripts/common/predictions.py`
- Test: `tests/test_predictions.py`

- [ ] **Step 1: Write the failing test**

```python
import pytest

from common.predictions import to_records


def test_coco_target_converts_xyxy_to_xywh():
    recs = to_records(7, [[10, 20, 30, 60]], [0.9], [3], "coco", 100)
    assert recs == [{"image_id": 7, "category_id": 3,
                     "bbox": [10.0, 20.0, 20.0, 40.0], "score": 0.9}]


def test_aitod_target_maps_and_drops_unmapped():
    boxes = [[0, 0, 5, 5], [1, 1, 4, 4], [2, 2, 9, 9]]
    recs = to_records(0, boxes, [0.5, 0.8, 0.7], [8, 4, 9], "aitod", 100)
    # motorcycle (4) dropped; truck (8) -> vehicle 5; boat (9) -> ship 3
    assert [(r["category_id"], r["score"]) for r in recs] == [(3, 0.7), (5, 0.5)]


def test_sorted_by_score_and_capped():
    boxes = [[0, 0, 1, 1]] * 4
    recs = to_records(1, boxes, [0.1, 0.4, 0.3, 0.2], [1, 1, 1, 1], "coco", 2)
    assert [r["score"] for r in recs] == [0.4, 0.3]


def test_empty_input():
    assert to_records(1, [], [], [], "aitod", 1500) == []


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        to_records(1, [[0, 0, 1, 1]], [0.5, 0.6], [1], "coco", 10)


def test_unknown_target_raises():
    with pytest.raises(ValueError):
        to_records(1, [[0, 0, 1, 1]], [0.5], [1], "visdrone", 10)
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_predictions.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.predictions'`

- [ ] **Step 3: Write `scripts/common/predictions.py`**

```python
"""Turn detector output into COCO-format result records.

Input boxes are [x1, y1, x2, y2] in original image pixels, with COCO category
ids. With target "aitod", ids are mapped to AI-TOD-v2 and detections of
unmapped classes are dropped. Records are sorted by score and capped at
max_dets (1,500 for AI-TOD-v2, which is what its evaluation counts).
"""
import numpy as np

from .classes import COCO_TO_AITOD


def to_records(image_id, boxes_xyxy, scores, coco_category_ids, target, max_dets):
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    cats = np.asarray(coco_category_ids, dtype=np.int64).reshape(-1)
    if not len(boxes) == len(scores) == len(cats):
        raise ValueError(f"lengths differ: {len(boxes)} boxes, "
                         f"{len(scores)} scores, {len(cats)} ids")
    if target == "aitod":
        cats = np.array([COCO_TO_AITOD.get(int(c), -1) for c in cats], dtype=np.int64)
        keep = cats >= 0
        boxes, scores, cats = boxes[keep], scores[keep], cats[keep]
    elif target != "coco":
        raise ValueError(f"unknown target {target!r}")
    order = np.argsort(-scores, kind="stable")[:max_dets]
    records = []
    for i in order:
        x1, y1, x2, y2 = boxes[i]
        records.append({
            "image_id": int(image_id),
            "category_id": int(cats[i]),
            "bbox": [round(float(x1), 2), round(float(y1), 2),
                     round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
            "score": round(float(scores[i]), 5),
        })
    return records
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_predictions.py`
Expected: `6 passed`

- [ ] **Step 5: Commit (after the user's go-ahead)**

```bash
git add scripts/common/predictions.py tests/test_predictions.py
git commit -m "feat: detector output to COCO result records"
```

---

### Task 3: Heatmap helpers

**Files:**
- Create: `scripts/common/heatmaps.py`
- Test: `tests/test_heatmaps.py`

- [ ] **Step 1: Write the failing test**

```python
import json
import os

import numpy as np

from common.heatmaps import crop_to_image, peaks_3x3, save_internals


def test_crop_removes_centernet_padding():
    # CenterNet --keep_res pads 800 px to 832 and centres the image:
    # 16 px border = 4 cells at stride 4
    maps = np.zeros((1, 208, 208), np.float32)
    maps[0, 4, 4] = 1.0
    out = crop_to_image(maps, x0=16, y0=16, width=800, height=800, stride=4)
    assert out.shape == (1, 200, 200)
    assert out[0, 0, 0] == 1.0


def test_crop_rounds_outwards():
    maps = np.zeros((2, 10, 10), np.float32)
    out = crop_to_image(maps, x0=2, y0=0, width=9, height=8, stride=4)
    assert out.shape == (2, 2, 3)   # cols 0..2 cover x 2..11; rows 0..1


def test_single_peak():
    maps = np.zeros((1, 5, 5), np.float32)
    maps[0, 2, 3] = 0.9
    maps[0, 2, 2] = 0.5
    peaks = peaks_3x3(maps, min_score=0.1)
    assert peaks.tolist() == [[0, 2, 3, np.float32(0.9)]]


def test_plateau_keeps_both_like_centernet():
    maps = np.zeros((1, 3, 4), np.float32)
    maps[0, 1, 1] = maps[0, 1, 2] = 0.6
    peaks = peaks_3x3(maps, min_score=0.1)
    assert [(int(p[1]), int(p[2])) for p in peaks] == [(1, 1), (1, 2)]


def test_border_peak_and_threshold():
    maps = np.zeros((2, 4, 4), np.float32)
    maps[1, 0, 0] = 0.3
    maps[0, 3, 3] = 0.05
    peaks = peaks_3x3(maps, min_score=0.1)
    assert peaks[:, :3].astype(int).tolist() == [[1, 0, 0]]


def test_no_peaks_gives_empty_array():
    assert peaks_3x3(np.zeros((1, 3, 3), np.float32), 0.1).shape == (0, 4)


def test_save_internals_round_trip(tmp_path):
    hm = np.random.default_rng(0).random((2, 6, 7)).astype(np.float32)
    peaks = peaks_3x3(hm, 0.5)
    save_internals(str(tmp_path), 42, {"hm": hm}, {"hm": peaks},
                   {"channels": [3, 9], "stride": 4})
    data = np.load(os.path.join(tmp_path, "42.npz"))
    assert data["hm"].dtype == np.float16
    assert np.allclose(data["hm"], hm, atol=1e-3)
    assert np.allclose(data["hm_peaks"], peaks, atol=1e-3)
    assert json.loads(str(data["meta"]))["channels"] == [3, 9]
    assert os.path.exists(os.path.join(tmp_path, "42_hm.png"))
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_heatmaps.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.heatmaps'`

- [ ] **Step 3: Write `scripts/common/heatmaps.py`**

```python
"""Heatmaps ("internals") of sample images: crop, find peaks, save.

Maps are (C, H, W) arrays on the network's output grid, already passed
through a sigmoid (values in [0, 1]). The network input is usually padded, so
crop_to_image keeps only the cells that cover the image itself.
peaks_3x3 applies CenterNet's rule: a cell is kept if it is at least as high
as its 8 neighbours (the 3x3 max-pool in the decoder), and here also above a
minimum score so the files stay small.
"""
import json
import math
import os

import cv2
import numpy as np


def crop_to_image(maps, x0, y0, width, height, stride):
    """Cells covering the image. (x0, y0) is the image's top-left corner inside
    the network input and width, height its size there, all in input pixels."""
    c0 = int(math.floor(x0 / stride))
    r0 = int(math.floor(y0 / stride))
    c1 = int(math.ceil((x0 + width) / stride))
    r1 = int(math.ceil((y0 + height) / stride))
    return maps[:, r0:r1, c0:c1]


def peaks_3x3(maps, min_score):
    """(N, 4) float32 array of channel, row, col, score."""
    maps = np.asarray(maps, dtype=np.float32)
    c, h, w = maps.shape
    padded = np.full((c, h + 2, w + 2), -np.inf, dtype=np.float32)
    padded[:, 1:-1, 1:-1] = maps
    neighbours = np.max(np.stack([padded[:, dy:dy + h, dx:dx + w]
                                  for dy in range(3) for dx in range(3)]), axis=0)
    ch, rr, cc = np.nonzero((maps >= neighbours) & (maps >= min_score))
    if len(ch) == 0:
        return np.zeros((0, 4), np.float32)
    return np.stack([ch, rr, cc, maps[ch, rr, cc]], axis=1).astype(np.float32)


def save_internals(out_dir, image_id, maps, peaks, meta):
    """Write <image_id>.npz (each map as float16, each peak array as
    <name>_peaks, meta as JSON) and <image_id>_<name>.png (max over channels,
    one pixel per cell, inferno colour map)."""
    os.makedirs(out_dir, exist_ok=True)
    arrays = {"meta": np.array(json.dumps(meta))}
    for name, m in maps.items():
        arrays[name] = np.asarray(m, dtype=np.float16)
        arrays[f"{name}_peaks"] = np.asarray(peaks[name], dtype=np.float32)
        top = np.clip(np.asarray(m, dtype=np.float32).max(axis=0), 0, 1)
        png = cv2.applyColorMap((top * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(os.path.join(out_dir, f"{image_id}_{name}.png"), png)
    np.savez_compressed(os.path.join(out_dir, f"{image_id}.npz"), **arrays)
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_heatmaps.py`
Expected: `7 passed`

- [ ] **Step 5: Commit (after the user's go-ahead)**

```bash
git add scripts/common/heatmaps.py tests/test_heatmaps.py
git commit -m "feat: heatmap cropping, 3x3 peaks and saving"
```

---

### Task 4: The fixed image sample

**Files:**
- Create: `scripts/common/sample.py`
- Test: `tests/test_sample.py`

- [ ] **Step 1: Write the failing test**

```python
from common.sample import pick_sample


def make(n_images):
    images = [{"id": i} for i in range(n_images)]
    # image i has i objects, so the densest images have the highest ids
    anns = [{"image_id": i, "iscrowd": 0} for i in range(n_images) for _ in range(i)]
    return images, anns


def test_same_seed_same_sample():
    images, anns = make(200)
    a = pick_sample(images, anns, n=50, seed=0, dense_share=0.5)
    b = pick_sample(images, anns, n=50, seed=0, dense_share=0.5)
    assert a == b
    assert len(a) == 50 and len(set(a)) == 50


def test_dense_half_comes_from_densest_images():
    images, anns = make(200)
    sample = pick_sample(images, anns, n=50, seed=0, dense_share=0.5)
    # dense pool = top 25 (n_dense) or top 10 % (20), whichever is larger: ids 175-199
    assert sum(1 for i in sample if i >= 175) >= 25


def test_no_dense_share():
    images, anns = make(100)
    sample = pick_sample(images, anns, n=10, seed=1, dense_share=0.0)
    assert len(sample) == 10


def test_crowd_boxes_do_not_count():
    images = [{"id": 0}, {"id": 1}]
    anns = [{"image_id": 0, "iscrowd": 1}] * 5 + [{"image_id": 1, "iscrowd": 0}]
    assert pick_sample(images, anns, n=1, seed=0, dense_share=1.0) == [1]
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_sample.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.sample'`

- [ ] **Step 3: Write `scripts/common/sample.py`**

```python
"""Pick the fixed sample of images whose heatmaps are saved.

A share of the sample (dense_share) is drawn from the densest images (the top
10 % by object count, or the top n_dense if that is more); the rest is drawn
from all other images. Crowd boxes don't count. Same seed, same sample.

Usage:
  python3 scripts/common/sample.py ann.json --n 50 --seed 0 \
      --dense-share 0.5 --out sample.json
"""
import argparse
import collections
import json
import random


def pick_sample(images, annotations, n, seed, dense_share, dense_pool_share=0.1):
    ids = sorted(img["id"] for img in images)
    counts = collections.Counter(a["image_id"] for a in annotations
                                 if not a.get("iscrowd", 0))
    rng = random.Random(seed)
    n_dense = int(round(n * dense_share))
    by_count = sorted(ids, key=lambda i: (-counts[i], i))
    pool_size = max(n_dense, int(len(ids) * dense_pool_share))
    dense = rng.sample(by_count[:pool_size], n_dense) if n_dense else []
    taken = set(dense)
    rest = rng.sample([i for i in ids if i not in taken], n - n_dense)
    return sorted(dense + rest)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ann")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dense-share", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.ann) as f:
        data = json.load(f)
    ids = pick_sample(data["images"], data["annotations"], args.n, args.seed,
                      args.dense_share)
    with open(args.out, "w") as f:
        json.dump({"annotation_file": args.ann, "n": args.n, "seed": args.seed,
                   "dense_share": args.dense_share, "image_ids": ids}, f, indent=1)
    print(f"{len(ids)} images -> {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_sample.py`
Expected: `4 passed`

- [ ] **Step 5: Make the AI-TOD-v2 sample on the Mac** (annotations are already in `../datasets/ai-tod-v2/`)

```bash
mkdir -p outputs/samples
.venv/bin/python scripts/common/sample.py ../datasets/ai-tod-v2/aitodv2_test.json \
    --n 50 --seed 0 --dense-share 0.5 --out outputs/samples/aitod-v2-test.json
```

Expected: `50 images -> outputs/samples/aitod-v2-test.json`. The COCO sample is made on the pod in Task 12 (`--dense-share 0`).

- [ ] **Step 6: Commit (after the user's go-ahead)**

```bash
git add scripts/common/sample.py tests/test_sample.py
git commit -m "feat: fixed image sample for saved heatmaps"
```

---

### Task 5: Run folders

**Files:**
- Create: `scripts/common/run_record.py`
- Test: `tests/test_run_record.py`

- [ ] **Step 1: Write the failing test**

```python
import hashlib
import json
import os

import pytest

from common.run_record import RunRecord, sha256_of


def test_creates_folder_and_writes_json(tmp_path):
    rec = RunRecord(str(tmp_path), "centernet-dla34", "coco-val")
    rec.write_json("settings.json", {"K": 100})
    with open(os.path.join(tmp_path, "centernet-dla34", "coco-val", "settings.json")) as f:
        assert json.load(f) == {"K": 100}
    rec.close()


def test_refuses_to_overwrite_finished_run(tmp_path):
    rec = RunRecord(str(tmp_path), "m", "r")
    rec.write_json("predictions.json", [])
    rec.close()
    with pytest.raises(FileExistsError):
        RunRecord(str(tmp_path), "m", "r")
    RunRecord(str(tmp_path), "m", "r", overwrite=True).close()


def test_progress_logs_every_100_and_at_end(tmp_path):
    rec = RunRecord(str(tmp_path), "m", "r")
    rec.start(250)
    for done in range(1, 251):
        rec.progress(done)
    rec.close()
    with open(os.path.join(tmp_path, "m", "r", "run.log")) as f:
        lines = f.read().splitlines()
    progress = [l for l in lines if "img/s" in l]
    assert len(progress) == 3            # 100, 200, 250
    assert "250/250 images" in progress[-1]


def test_sha256(tmp_path):
    p = tmp_path / "w.pth"
    p.write_bytes(b"weights")
    assert sha256_of(str(p)) == hashlib.sha256(b"weights").hexdigest()
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_run_record.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.run_record'`

- [ ] **Step 3: Write `scripts/common/run_record.py`**

```python
"""One folder per run: outputs/<model>/<run>/ with settings, log and results.

A folder that already holds predictions.json is a finished run and is not
overwritten unless overwrite=True. progress() logs every 100 images and at
the end, with speed and time left.
"""
import datetime
import hashlib
import json
import os
import subprocess
import time


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_state(repo_dir):
    """Commit of repo_dir and whether it has uncommitted changes."""
    try:
        commit = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                                         text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", repo_dir, "status",
                                              "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


class RunRecord:
    def __init__(self, outputs_root, model, run, overwrite=False):
        self.dir = os.path.join(outputs_root, model, run)
        if os.path.exists(os.path.join(self.dir, "predictions.json")) and not overwrite:
            raise FileExistsError(f"{self.dir} already has predictions.json")
        os.makedirs(self.dir, exist_ok=True)
        self._log = open(os.path.join(self.dir, "run.log"), "a")
        self._t0 = None
        self._total = None

    def path(self, name):
        return os.path.join(self.dir, name)

    def write_json(self, name, data):
        with open(self.path(name), "w") as f:
            json.dump(data, f, indent=1)

    def log(self, msg):
        line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}"
        self._log.write(line + "\n")
        self._log.flush()
        print(line, flush=True)

    def start(self, total):
        self._t0 = time.time()
        self._total = total
        self.log(f"start: {total} images")

    def progress(self, done, every=100):
        if done % every and done != self._total:
            return
        elapsed = time.time() - self._t0
        rate = done / elapsed if elapsed > 0 else float("inf")
        left = (self._total - done) / rate if rate not in (0, float("inf")) else 0.0
        self.log(f"{done}/{self._total} images, {rate:.2f} img/s, "
                 f"{left / 60:.1f} min left")

    def close(self):
        self._log.close()
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_run_record.py`
Expected: `4 passed`

- [ ] **Step 5: Commit (after the user's go-ahead)**

```bash
git add scripts/common/run_record.py tests/test_run_record.py
git commit -m "feat: run folders with settings and progress log"
```

---

### Task 6: Scoring

**Files:**
- Create: `scripts/evaluation/evaluate.py`
- Test: `tests/test_evaluate.py`

- [ ] **Step 1: Write the failing test**

```python
import json

import pytest

from evaluate import evaluate


def write_gt(path):
    gt = {
        "images": [{"id": 0, "width": 100, "height": 100, "file_name": "a.png"},
                   {"id": 1, "width": 100, "height": 100, "file_name": "b.png"}],
        "categories": [{"id": 5, "name": "vehicle"}],
        "annotations": [
            {"id": 1, "image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40],
             "area": 1600, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40],
             "area": 1600, "iscrowd": 0},
        ],
    }
    path.write_text(json.dumps(gt))


def test_perfect_predictions_score_one(tmp_path):
    write_gt(tmp_path / "gt.json")
    preds = [{"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9},
             {"image_id": 1, "category_id": 5, "bbox": [50, 50, 40, 40], "score": 0.8}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    assert out["stats"][0] == pytest.approx(1.0)
    assert out["num_predictions"] == 2
    assert "Average Precision" in out["summary"]


def test_no_predictions(tmp_path):
    write_gt(tmp_path / "gt.json")
    (tmp_path / "p.json").write_text("[]")
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "coco")
    assert out["stats"] is None


def test_aitod_kind(tmp_path):
    pytest.importorskip("aitodpycocotools")
    write_gt(tmp_path / "gt.json")
    preds = [{"image_id": 0, "category_id": 5, "bbox": [10, 10, 40, 40], "score": 0.9}]
    (tmp_path / "p.json").write_text(json.dumps(preds))
    out = evaluate(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), "aitod")
    assert out["kind"] == "aitod" and out["stats"] is not None
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_evaluate.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'evaluate'`

- [ ] **Step 3: Write `scripts/evaluation/evaluate.py`**

```python
"""Score a predictions.json against a COCO-format annotation file.

kind "coco" uses pycocotools; kind "aitod" uses cocoapi-aitod
(aitodpycocotools), which reports the AI-TOD size bins (very tiny, tiny,
small, medium) and is what published AI-TOD-v2 results use.

Usage:
  python3 scripts/evaluation/evaluate.py --ann ann.json --pred predictions.json \
      --kind aitod --out scores.json
"""
import argparse
import contextlib
import io
import json


def evaluate(ann_file, pred_file, kind):
    if kind == "coco":
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    elif kind == "aitod":
        from aitodpycocotools.coco import COCO
        from aitodpycocotools.cocoeval import COCOeval
    else:
        raise ValueError(f"unknown kind {kind!r}")
    with open(pred_file) as f:
        preds = json.load(f)
    result = {"kind": kind, "ann_file": ann_file, "pred_file": pred_file,
              "num_predictions": len(preds)}
    if not preds:
        return {**result, "stats": None, "summary": "no predictions"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt = COCO(ann_file)
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {**result, "maxDets": [int(m) for m in ev.params.maxDets],
            "stats": [float(s) for s in ev.stats], "summary": buf.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ann", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--kind", choices=["coco", "aitod"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = evaluate(args.ann, args.pred, args.kind)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(out["summary"])


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_evaluate.py`
Expected: `2 passed, 1 skipped` on the Mac (aitodpycocotools is installed only on the pod, where the same command gives `3 passed`).

- [ ] **Step 5: Commit (after the user's go-ahead)**

```bash
git add scripts/evaluation/evaluate.py tests/test_evaluate.py
git commit -m "feat: scoring with pycocotools and cocoapi-aitod"
```

---

### Task 7: MMDetection config adapters

**Files:**
- Create: `scripts/common/mmdet_cfg.py`
- Test: `tests/test_mmdet_cfg.py`

- [ ] **Step 1: Write the failing test**

```python
import pytest

from common.mmdet_cfg import adapt_test_pipeline, set_max_detections

CORNERNET_PIPELINE = [
    {"type": "LoadImageFromFile"},
    {"type": "RandomCenterCropPad", "crop_size": None, "test_mode": True,
     "test_pad_mode": ["logical_or", 127]},
    {"type": "PackDetInputs", "meta_keys": ("img_id", "border")},
]
UPDATE_PIPELINE = [
    {"type": "LoadImageFromFile"},
    {"type": "Resize", "scale": (1333, 800), "keep_ratio": True},
    {"type": "LoadAnnotations", "with_bbox": True},
    {"type": "PackDetInputs"},
]


def test_no_factor_only_drops_annotations():
    out = adapt_test_pipeline(UPDATE_PIPELINE, None)
    assert [s["type"] for s in out] == ["LoadImageFromFile", "Resize", "PackDetInputs"]
    assert out[1]["scale"] == (1333, 800)


def test_factor_replaces_resize():
    out = adapt_test_pipeline(UPDATE_PIPELINE, 2.0)
    assert out[1] == {"type": "Resize", "scale_factor": 2.0, "keep_ratio": True}


def test_factor_inserts_resize_when_missing():
    out = adapt_test_pipeline(CORNERNET_PIPELINE, 1.0)
    assert [s["type"] for s in out] == ["LoadImageFromFile", "Resize",
                                       "RandomCenterCropPad", "PackDetInputs"]
    assert out[1]["scale_factor"] == 1.0
    # CornerNet packs only listed meta keys; the scale factor must travel too
    assert "scale_factor" in out[-1]["meta_keys"]


def test_input_not_mutated():
    adapt_test_pipeline(UPDATE_PIPELINE, 2.0)
    adapt_test_pipeline(CORNERNET_PIPELINE, 2.0)
    assert UPDATE_PIPELINE[1]["scale"] == (1333, 800)
    assert CORNERNET_PIPELINE[-1]["meta_keys"] == ("img_id", "border")


def test_missing_loader_raises():
    with pytest.raises(ValueError):
        adapt_test_pipeline([{"type": "PackDetInputs"}], 2.0)


def test_cornernet_limits():
    cfg = {"corner_topk": 100, "local_maximum_kernel": 3, "max_per_img": 100}
    out = set_max_detections(cfg, 1500)
    assert out["max_per_img"] == 1500 and out["corner_topk"] == 1500
    assert cfg["max_per_img"] == 100


def test_update_limits():
    cfg = {"nms_pre": 1000, "score_thr": 0.05, "max_per_img": 100}
    out = set_max_detections(cfg, 1500)
    assert out["nms_pre"] == 1500 and out["max_per_img"] == 1500
    assert set_max_detections(cfg, 100)["nms_pre"] == 1000
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_mmdet_cfg.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.mmdet_cfg'`

- [ ] **Step 3: Write `scripts/common/mmdet_cfg.py`**

```python
"""Adapt an MMDetection 3.x test config for our runs.

Works on plain lists and dicts (MMEngine ConfigDicts are dicts), so it can be
tested without MMDetection.

adapt_test_pipeline drops LoadAnnotations (we run on images only) and, given a
scale factor, enlarges each image by that factor: it replaces every Resize
step, or inserts one after LoadImageFromFile when the config has none
(CornerNet's test pipeline only pads). Boxes come back in original image
pixels because MMDetection divides by the stored scale_factor; a
PackDetInputs step with an explicit meta_keys list (CornerNet's) gets
"scale_factor" added so that it is stored.

set_max_detections raises the per-image limits to k: max_per_img always;
corner_topk (CornerNet) and nms_pre (dense heads) only upwards.
"""
import copy


def adapt_test_pipeline(pipeline, scale_factor):
    out = [copy.deepcopy(s) for s in pipeline
           if not s["type"].endswith("LoadAnnotations")]
    if scale_factor is None:
        return out
    resize = {"type": "Resize", "scale_factor": float(scale_factor), "keep_ratio": True}
    resize_steps = [i for i, s in enumerate(out) if s["type"].endswith("Resize")]
    if resize_steps:
        for i in resize_steps:
            out[i] = dict(resize)
    else:
        loaders = [i for i, s in enumerate(out)
                   if s["type"].endswith("LoadImageFromFile")]
        if not loaders:
            raise ValueError("pipeline has no LoadImageFromFile step")
        out.insert(loaders[0] + 1, dict(resize))
    for step in out:
        keys = step.get("meta_keys")
        if step["type"].endswith("PackDetInputs") and keys is not None \
                and "scale_factor" not in keys:
            step["meta_keys"] = tuple(keys) + ("scale_factor",)
    return out


def set_max_detections(test_cfg, k):
    cfg = copy.deepcopy(test_cfg)
    cfg["max_per_img"] = k
    if "corner_topk" in cfg:
        cfg["corner_topk"] = max(cfg["corner_topk"], k)
    if "nms_pre" in cfg:
        cfg["nms_pre"] = max(cfg["nms_pre"], k)
    return cfg
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_mmdet_cfg.py`
Expected: `7 passed`

- [ ] **Step 5: Commit (after the user's go-ahead)**

```bash
git add scripts/common/mmdet_cfg.py tests/test_mmdet_cfg.py
git commit -m "feat: MMDetection test-config adapters"
```

---

### Task 8: DCN replacement for the CenterNet code

**Files:**
- Create: `scripts/patches/centernet_dcn_v2.py`
- Test: `tests/test_dcn_patch.py`

The official CenterNet builds DCNv2 as a CUDA extension for PyTorch 0.4.1.
This file replaces `src/lib/models/networks/DCNv2/dcn_v2.py` in the CenterNet
checkout with the same classes and parameter names, computed by
`torchvision.ops.deform_conv2d`, so the published checkpoints load unchanged.
The COCO reproduction in Task 14 is the real check that it computes the same
thing.

- [ ] **Step 1: Write the failing test**

```python
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import torch.nn.functional as F  # noqa: E402

PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "patches",
                    "centernet_dcn_v2.py")


def load():
    spec = importlib.util.spec_from_file_location("dcn", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parameter_names_match_checkpoints():
    m = load().DCN(4, 6, kernel_size=3, stride=1, padding=1)
    assert set(m.state_dict()) == {"weight", "bias", "conv_offset_mask.weight",
                                   "conv_offset_mask.bias"}


def test_zero_offsets_give_half_masked_conv():
    torch.manual_seed(0)
    m = load().DCN(4, 6, kernel_size=3, stride=1, padding=1)
    x = torch.randn(2, 4, 9, 9)
    # offset conv is zero-initialised: offsets 0, mask sigmoid(0) = 0.5
    expected = 0.5 * F.conv2d(x, m.weight, None, 1, 1) + m.bias.view(1, -1, 1, 1)
    assert torch.allclose(m(x), expected, atol=1e-5)


def test_offset_layout_is_dy_dx_interleaved():
    torch.manual_seed(0)
    m = load().DCNv2(3, 5, kernel_size=3, stride=1, padding=1)
    x = torch.randn(1, 3, 8, 8)
    offset = torch.zeros(1, 18, 8, 8)
    offset[:, 1::2] = 1.0                    # dx = +1 for every kernel point
    mask = torch.ones(1, 9, 8, 8)
    shifted = torch.zeros_like(x)
    shifted[..., :-1] = x[..., 1:]
    expected = F.conv2d(shifted, m.weight, m.bias, 1, 1)
    out = m(x, offset, mask)
    # column 0 differs only because conv pads with zeros where DCN reads x[0]
    assert torch.allclose(out[..., 1:], expected[..., 1:], atol=1e-5)
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `.venv/bin/python -m pytest tests/test_dcn_patch.py`
Expected: FAIL with `FileNotFoundError` for `centernet_dcn_v2.py`

- [ ] **Step 3: Write `scripts/patches/centernet_dcn_v2.py`**

```python
"""Drop-in replacement for CenterNet's DCNv2 module, on torchvision.

Copy over src/lib/models/networks/DCNv2/dcn_v2.py in the official CenterNet
checkout (scripts/pod/setup_pod.sh does it). Same class names, arguments and
parameter names as the original (weight, bias, conv_offset_mask), so the
published checkpoints load unchanged. The computation is modulated deformable
convolution (DCNv2) by torchvision.ops.deform_conv2d, which takes offsets as
(dy, dx) pairs per kernel point, as the original CUDA code does.
The pooling classes of the original are not used by object detection
(ctdet) and are left out.
"""
import math

import torch
from torch import nn
from torch.nn.modules.utils import _pair
from torchvision.ops import deform_conv2d


class DCNv2(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 dilation=1, deformable_groups=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.deformable_groups = deformable_groups
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels,
                                                *self.kernel_size))
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1.0 / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.zero_()

    def forward(self, input, offset, mask):
        return deform_conv2d(input, offset, self.weight, self.bias,
                             stride=self.stride, padding=self.padding,
                             dilation=self.dilation, mask=mask)


class DCN(DCNv2):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 dilation=1, deformable_groups=1):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding,
                         dilation, deformable_groups)
        self.conv_offset_mask = nn.Conv2d(
            self.in_channels,
            self.deformable_groups * 3 * self.kernel_size[0] * self.kernel_size[1],
            kernel_size=self.kernel_size, stride=(self.stride, self.stride),
            padding=(self.padding, self.padding), bias=True)
        self.init_offset()

    def init_offset(self):
        self.conv_offset_mask.weight.data.zero_()
        self.conv_offset_mask.bias.data.zero_()

    def forward(self, input):
        out = self.conv_offset_mask(input)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        return deform_conv2d(input, offset, self.weight, self.bias,
                             stride=self.stride, padding=self.padding,
                             dilation=self.dilation, mask=mask)
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_dcn_patch.py`
Expected: `3 passed`

- [ ] **Step 5: Run the whole suite**

Run: `.venv/bin/python -m pytest`
Expected: `37 passed, 1 skipped`

- [ ] **Step 6: Commit (after the user's go-ahead)**

```bash
git add scripts/patches/centernet_dcn_v2.py tests/test_dcn_patch.py
git commit -m "feat: torchvision DCN for the official CenterNet code"
```

---

### Task 9: CenterNet runner

**Files:**
- Create: `scripts/inference/run_centernet.py`

This runs only on the pod (it needs CUDA and the CenterNet checkout); it is
checked by the smoke test in Task 13 and the COCO reproduction in Task 14.
It repeats what `CtdetDetector.run()` does, step by step, so it can keep the
heatmap of sample images and raise the hard-coded limit of 100 detections.

- [ ] **Step 1: Write `scripts/inference/run_centernet.py`**

```python
"""Run the official CenterNet (ctdet) on a COCO-format dataset.

Calls the official CtdetDetector (pre_process, process, post_process,
merge_outputs), the same steps as CtdetDetector.run(), so that the heatmap of
sample images can be kept. Test settings are the official ones (--keep_res:
original size padded to a multiple of 32, or 128 for Hourglass), plus:
  --scale   enlarge images by this factor (CenterNet's --test_scales)
  --K       detections per image; also sets the detector's max_per_image,
            which the official code fixes at 100
  --flip    flip testing
  --target  coco (keep COCO ids) or aitod (map to AI-TOD-v2, drop the rest)
Writes outputs/<model>/<run>/: settings.json, predictions.json, run.log and,
for the images in --sample, internals/<image_id>.npz and PNGs.

Usage (on the pod, env-modern):
  python scripts/inference/run_centernet.py --centernet /workspace/code/CenterNet \
      --model centernet-dla34 --arch dla_34 \
      --weights /workspace/checkpoints/centernet-dla34/ctdet_coco_dla_2x.pth \
      --ann /workspace/data/coco/annotations/instances_val2017.json \
      --images /workspace/data/coco/val2017 --target coco --K 100 \
      --run coco-val --outputs /workspace/outputs \
      --sample /workspace/outputs/samples/coco-val.json
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common.classes import AITOD_MAPPED_COCO_INDICES, COCO_IDS, coco_index  # noqa: E402
from common.heatmaps import crop_to_image, peaks_3x3, save_internals  # noqa: E402
from common.predictions import to_records  # noqa: E402
from common.run_record import RunRecord, git_state, sha256_of  # noqa: E402


def build_detector(centernet_root, arch, weights, K, scale, flip):
    sys.path.insert(0, os.path.join(centernet_root, "src", "lib"))
    from detectors.detector_factory import detector_factory
    from opts import opts
    args = ["ctdet", "--arch", arch, "--load_model", weights, "--keep_res",
            "--K", str(K), "--test_scales", str(scale)]
    if flip:
        args.append("--flip_test")
    opt = opts().init(args)
    detector = detector_factory[opt.task](opt)
    detector.max_per_image = K
    return detector, opt


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--centernet", required=True, help="official CenterNet checkout")
    p.add_argument("--model", required=True, help="model folder name, e.g. centernet-dla34")
    p.add_argument("--arch", required=True, help="resdcn_18, resdcn_101, dla_34 or hourglass")
    p.add_argument("--weights", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--target", choices=["coco", "aitod"], required=True)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--run", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--sample", help="JSON from scripts/common/sample.py")
    p.add_argument("--min-peak", type=float, default=0.01)
    p.add_argument("--limit", type=int, help="only the first N images (smoke tests)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import cv2
    import numpy as np
    import torch

    with open(args.ann) as f:
        ann = json.load(f)
    images = ann["images"][: args.limit] if args.limit else ann["images"]
    sample = set()
    if args.sample:
        with open(args.sample) as f:
            sample = set(json.load(f)["image_ids"])
    gt_classes = {}
    for a in ann["annotations"]:
        gt_classes.setdefault(a["image_id"], set()).add(a["category_id"])

    rec = RunRecord(args.outputs, args.model, args.run, overwrite=args.overwrite)
    detector, opt = build_detector(args.centernet, args.arch, args.weights,
                                   args.K, args.scale, args.flip)
    max_dets = args.K
    rec.write_json("settings.json", {
        "runner": "run_centernet.py", "model": args.model, "arch": args.arch,
        "weights": args.weights, "weights_sha256": sha256_of(args.weights),
        "ann": args.ann, "images": args.images, "target": args.target,
        "K": args.K, "max_per_image": detector.max_per_image, "scale": args.scale,
        "flip": args.flip, "keep_res": True, "pad": opt.pad,
        "down_ratio": opt.down_ratio, "num_images": len(images),
        "sample": args.sample, "min_peak": args.min_peak,
        "our_repo": git_state(os.path.dirname(HERE)),
        "centernet_repo": git_state(args.centernet),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    })

    records = []
    rec.start(len(images))
    for done, img_info in enumerate(images, 1):
        img = cv2.imread(os.path.join(args.images, img_info["file_name"]))
        if img is None:
            raise FileNotFoundError(img_info["file_name"])
        h, w = img.shape[:2]
        inp, meta = detector.pre_process(img, args.scale)
        output, dets = detector.process(inp.to(opt.device))
        dets = detector.post_process(dets, meta, args.scale)
        results = detector.merge_outputs([dets])
        boxes, scores, cats = [], [], []
        for j in range(1, 81):
            if len(results[j]):
                boxes.append(results[j][:, :4])
                scores.append(results[j][:, 4])
                cats.append(np.full(len(results[j]), COCO_IDS[j - 1]))
        if boxes:
            records += to_records(img_info["id"], np.concatenate(boxes),
                                  np.concatenate(scores), np.concatenate(cats),
                                  args.target, max_dets)

        if img_info["id"] in sample and not args.flip:
            if args.target == "aitod":
                channels = list(AITOD_MAPPED_COCO_INDICES)
            else:
                channels = sorted(coco_index(c) for c in gt_classes.get(img_info["id"], ()))
            if channels:
                hm = output["hm"][0].detach().cpu().numpy()  # sigmoid applied in process()
                x0 = meta["s"][0] / 2 - meta["c"][0]
                y0 = meta["s"][1] / 2 - meta["c"][1]
                hm = crop_to_image(hm[channels], x0, y0, int(w * args.scale),
                                   int(h * args.scale), opt.down_ratio)
                save_internals(rec.path("internals"), img_info["id"], {"hm": hm},
                               {"hm": peaks_3x3(hm, args.min_peak)},
                               {"channels_coco_index": channels,
                                "stride_in_original_pixels": opt.down_ratio / args.scale,
                                "image_size": [w, h]})
        rec.progress(done)

    rec.write_json("predictions.json", records)
    rec.log(f"done: {len(records)} detections")
    rec.close()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Check it parses on the Mac**

Run: `.venv/bin/python scripts/inference/run_centernet.py --help`
Expected: the usage text, exit code 0 (heavy imports happen after argument parsing).

- [ ] **Step 3: Commit (after the user's go-ahead)**

```bash
git add scripts/inference/run_centernet.py
git commit -m "feat: runner for the official CenterNet code"
```

---

### Task 10: MMDetection runner

**Files:**
- Create: `scripts/inference/run_mmdet.py`

- [ ] **Step 1: Write `scripts/inference/run_mmdet.py`**

```python
"""Run an MMDetection 3.x detector on a COCO-format dataset.

Supports CornerNet (Hourglass-104) and CenterNet Update (R-50 FPN) with their
published COCO weights. Uses init_detector / inference_detector with the
model's own config, changed only by:
  --scale   AI-TOD runs: enlarge images by this factor (a Resize step);
            omit for COCO runs, which keep the config's own resizing
  --K       per-image detection limit (max_per_img, and corner_topk or
            nms_pre when they are lower)
  --target  coco or aitod (map to AI-TOD-v2, drop the rest)
For images in --sample, a forward hook on the head keeps the heatmaps:
CornerNet's top-left and bottom-right corner heatmaps (last hourglass stack),
CenterNet Update's finest-level (stride 8) centre heatmap.
Flip testing (CornerNet's published 41.2 AP) is done with MMDetection's own
tools/test.py --tta, see docs/baseline-runs.md.

Usage (on the pod, env-modern):
  python scripts/inference/run_mmdet.py --family cornernet --model cornernet-hourglass104 \
      --config /workspace/code/mmdetection/configs/cornernet/cornernet_hourglass104_8xb6-210e-mstest_coco.py \
      --weights /workspace/checkpoints/cornernet-hourglass104/<file>.pth \
      --ann ... --images ... --target aitod --scale 1 --K 1500 \
      --run aitod-test-1x-k1500 --outputs /workspace/outputs --sample ...
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common.classes import AITOD_MAPPED_COCO_INDICES, COCO_IDS, coco_index  # noqa: E402
from common.heatmaps import crop_to_image, peaks_3x3, save_internals  # noqa: E402
from common.mmdet_cfg import adapt_test_pipeline, set_max_detections  # noqa: E402
from common.predictions import to_records  # noqa: E402
from common.run_record import RunRecord, git_state, sha256_of  # noqa: E402

FAMILIES = ("cornernet", "centernet_update")


def heatmaps_from_head(family, head_out):
    """Sigmoid heatmaps (C, H, W) by name, and their stride in input pixels."""
    if family == "cornernet":
        tl_heats, br_heats = head_out[0], head_out[1]
        return {"tl": tl_heats[-1][0].sigmoid(), "br": br_heats[-1][0].sigmoid()}, 4
    cls_scores = head_out[0]
    return {"hm": cls_scores[0][0].sigmoid()}, 8


def image_window(family, metainfo):
    """Top-left corner and size of the image inside the network input."""
    h, w = metainfo["img_shape"][:2]
    if family == "cornernet":
        top, bottom, left, right = metainfo["border"]
        return left, top, right - left, bottom - top
    return 0, 0, w, h


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--target", choices=["coco", "aitod"], required=True)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--scale", type=float, help="AI-TOD runs only; omit for COCO")
    p.add_argument("--run", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--sample")
    p.add_argument("--min-peak", type=float, default=0.01)
    p.add_argument("--limit", type=int)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    import numpy as np
    import torch
    from mmdet.apis import inference_detector, init_detector
    from mmengine.config import Config

    cfg = Config.fromfile(args.config)
    cfg.test_dataloader.dataset.pipeline = adapt_test_pipeline(
        cfg.test_dataloader.dataset.pipeline, args.scale)
    cfg.model.test_cfg = set_max_detections(cfg.model.test_cfg, args.K)
    model = init_detector(cfg, args.weights, device="cuda:0")

    captured = {}
    model.bbox_head.register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("out", out))

    with open(args.ann) as f:
        ann = json.load(f)
    images = ann["images"][: args.limit] if args.limit else ann["images"]
    sample = set()
    if args.sample:
        with open(args.sample) as f:
            sample = set(json.load(f)["image_ids"])
    gt_classes = {}
    for a in ann["annotations"]:
        gt_classes.setdefault(a["image_id"], set()).add(a["category_id"])

    rec = RunRecord(args.outputs, args.model, args.run, overwrite=args.overwrite)
    rec.write_json("settings.json", {
        "runner": "run_mmdet.py", "family": args.family, "model": args.model,
        "config": args.config, "weights": args.weights,
        "weights_sha256": sha256_of(args.weights), "ann": args.ann,
        "images": args.images, "target": args.target, "K": args.K,
        "scale": args.scale, "test_cfg": dict(cfg.model.test_cfg),
        "test_pipeline": [dict(s) for s in cfg.test_dataloader.dataset.pipeline],
        "num_images": len(images), "sample": args.sample, "min_peak": args.min_peak,
        "our_repo": git_state(os.path.dirname(HERE)),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    })

    records = []
    rec.start(len(images))
    for done, img_info in enumerate(images, 1):
        path = os.path.join(args.images, img_info["file_name"])
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        result = inference_detector(model, path)
        inst = result.pred_instances
        labels = inst.labels.cpu().numpy()
        records += to_records(img_info["id"], inst.bboxes.cpu().numpy(),
                              inst.scores.cpu().numpy(),
                              np.array([COCO_IDS[l] for l in labels], dtype=np.int64),
                              args.target, args.K)

        if img_info["id"] in sample:
            if args.target == "aitod":
                channels = list(AITOD_MAPPED_COCO_INDICES)
            else:
                channels = sorted(coco_index(c) for c in gt_classes.get(img_info["id"], ()))
            if channels:
                maps, stride = heatmaps_from_head(args.family, captured["out"])
                x0, y0, ww, hh = image_window(args.family, result.metainfo)
                cropped = {name: crop_to_image(m[channels].detach().cpu().numpy(),
                                               x0, y0, ww, hh, stride)
                           for name, m in maps.items()}
                scale = args.scale or result.metainfo.get("scale_factor", (1.0, 1.0))[0]
                save_internals(rec.path("internals"), img_info["id"], cropped,
                               {n: peaks_3x3(m, args.min_peak) for n, m in cropped.items()},
                               {"channels_coco_index": channels,
                                "stride_in_original_pixels": stride / scale,
                                "image_size": [img_info["width"], img_info["height"]]})
        rec.progress(done)

    rec.write_json("predictions.json", records)
    rec.log(f"done: {len(records)} detections")
    rec.close()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Check it parses on the Mac**

Run: `.venv/bin/python scripts/inference/run_mmdet.py --help`
Expected: the usage text, exit code 0.

- [ ] **Step 3: Commit (after the user's go-ahead)**

```bash
git add scripts/inference/run_mmdet.py
git commit -m "feat: runner for MMDetection 3.x detectors"
```

---

### Task 11: Pod setup script

**Files:**
- Create: `requirements-pod.txt`, `scripts/pod/setup_pod.sh`

- [ ] **Step 1: Write `requirements-pod.txt`** (torch and MMCV are installed by the script from their own indexes)

```
numpy==1.23.5
opencv-python-headless==4.8.1.78
pycocotools==2.0.7
Cython==3.0.10
progress==1.6
easydict==1.13
scipy==1.11.4
matplotlib==3.8.4
pytest==8.3.3
mmengine==0.10.4
mmdet==3.3.0
```

- [ ] **Step 2: Write `scripts/pod/setup_pod.sh`**

```bash
#!/usr/bin/env bash
# Build env-modern and the CenterNet checkout on a RunPod pod.
# Everything lives on the network volume at /workspace, so a new pod
# only needs `source /workspace/envs/env-modern/bin/activate`.
# Usage: bash scripts/pod/setup_pod.sh   (from /workspace/code/tiny-object-detection)
set -euo pipefail

WS=/workspace
REPO="$(cd "$(dirname "$0")/.." && pwd)"
CENTERNET_COMMIT=4c50fd3a46bdf63dbf2082c5cbb3458d39579e6c
MMDET_TAG=v3.3.0

mkdir -p "$WS"/{code,envs,data,checkpoints,outputs}
command -v uv >/dev/null || pip install uv

if [ ! -d "$WS/envs/env-modern" ]; then
  uv venv "$WS/envs/env-modern" --python 3.10
fi
# shellcheck disable=SC1091
source "$WS/envs/env-modern/bin/activate"
uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
uv pip install -r "$REPO/requirements-pod.txt"
uv pip install "git+https://github.com/jwwangchn/cocoapi-aitod.git#subdirectory=aitodpycocotools"

cd "$WS/code"
if [ ! -d CenterNet ]; then
  git clone https://github.com/xingyizhou/CenterNet.git
fi
git -C CenterNet checkout "$CENTERNET_COMMIT"
cp "$REPO/scripts/patches/centernet_dcn_v2.py" \
   CenterNet/src/lib/models/networks/DCNv2/dcn_v2.py

if [ ! -d mmdetection ]; then
  git clone --depth 1 --branch "$MMDET_TAG" https://github.com/open-mmlab/mmdetection.git
fi

echo "--- checks"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import mmcv, mmdet; from mmcv.ops import CornerPool; print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__)"
python -c "import aitodpycocotools; print('aitodpycocotools ok')"
python -c "import sys; sys.path.insert(0, '$WS/code/CenterNet/src/lib'); from models.networks.DCNv2.dcn_v2 import DCN; print('CenterNet DCN patch ok')"
cd "$REPO" && python -m pytest
```

- [ ] **Step 3: Lint it on the Mac**

Run: `bash -n scripts/pod/setup_pod.sh && echo ok`
Expected: `ok`

- [ ] **Step 4: Commit (after the user's go-ahead)**

```bash
git add requirements-pod.txt scripts/pod/setup_pod.sh
git commit -m "feat: pod setup for the modern environment"
```

---

### Task 12: Pod, repo and downloads — USER GATES

Every step here waits for the user's explicit OK.

- [ ] **Step 1: Push the branch** (needs the go-ahead; the repo is public, so the pod can clone it)

```bash
git push -u origin feat/baseline-runs
```

- [ ] **Step 2: Create the network volume and the pod** (needs the go-ahead, with prices read from the RunPod catalog at that moment and stated to the user)
  - Network volume: 150 GB, in a data centre that has A40s (COCO val 1 GB + AI-TOD test images + weights ≈ 2 GB + outputs; group B later adds more).
  - Pod: 1× A40, image `runpod/pytorch` with CUDA 12.1, volume mounted at `/workspace`.

- [ ] **Step 3: Clone and set up** (through RunPod `exec-pod`, one command per call; long commands detached, as the RunPod tool notes say)

```bash
git clone --branch feat/baseline-runs https://github.com/Ikkjo/tiny-object-detection.git /workspace/code/tiny-object-detection
sh -c "nohup bash /workspace/code/tiny-object-detection/scripts/pod/setup_pod.sh > /workspace/setup.log 2>&1 &"
tail -n 30 /workspace/setup.log
```

Expected at the end of `setup.log`: `torch 2.1.2+cu121 cuda True NVIDIA A40`, the mmcv/mmdet versions, `aitodpycocotools ok`, `CenterNet detector factory and models ok`, `40 passed`; no conflicts from `uv pip check`.

- [ ] **Step 4: Downloads** (needs the go-ahead; state sizes first)
  - COCO val 2017: `http://images.cocodataset.org/zips/val2017.zip` and `http://images.cocodataset.org/annotations/annotations_trainval2017.zip` → `/workspace/data/coco/`, unzip.
  - AI-TOD-v2 annotations: copy the four JSONs from the Mac (`../datasets/ai-tod-v2/`), or download from the [AI-TOD-v2 Google Drive folder](https://drive.google.com/drive/folders/1Er14atDO1cBraBD4DSFODZV1x7NHO_PY) → `/workspace/data/ai-tod-v2/annotations/`.
  - AI-TOD test images: from DQ-DETR's prepared folder ([Google Drive](https://drive.google.com/drive/folders/1CowS5BrujefWQxxlmOFfUuLOfUUm8w6U)); check its size before downloading → `/workspace/data/ai-tod-v2/images/test/`.
  - Weights → `/workspace/checkpoints/<model>/`:
    - CenterNet (Google Drive files from the [model zoo](https://github.com/xingyizhou/CenterNet/blob/master/readme/MODEL_ZOO.md)): `ctdet_coco_resdcn18` id `1RtFps3kQAyLjQyzCao7pPDclOBQ64Vyp` → `centernet-resdcn18/`; `ctdet_coco_resdcn101` id `1tKkSyzC3iWmM6XTYNJrC4XLCIToDmnHz` → `centernet-resdcn101/`; `ctdet_coco_dla_2x` id `18Q3fzzAsha_3Qid6mn4jcIFPeOGUaj1d` → `centernet-dla34/`; `ctdet_coco_hg` id `13F904yXltGIqa_K3g3-FLleaNX0n7c9O` → `centernet-hourglass104/`. Download with `gdown` (`uv pip install gdown`, then `gdown <id> -O <path>`).
    - CornerNet: `https://download.openmmlab.com/mmdetection/v2.0/cornernet/cornernet_hourglass104_mstest_8x6_210e_coco/cornernet_hourglass104_mstest_8x6_210e_coco_20200825_150618-79b44c30.pth` → `cornernet-hourglass104/`.
    - CenterNet Update: `https://download.openmmlab.com/mmdetection/v3.0/centernet/centernet-update_r50-caffe_fpn_ms-1x_coco/centernet-update_r50-caffe_fpn_ms-1x_coco_20230512_203845-8306baf2.pth` → `centernet-update-r50-fpn/`.

- [ ] **Step 5: Check the AI-TOD images match the annotation file**

```bash
python -c "
import json, os
d = json.load(open('/workspace/data/ai-tod-v2/annotations/aitodv2_test.json'))
missing = [i['file_name'] for i in d['images'] if not os.path.exists(os.path.join('/workspace/data/ai-tod-v2/images/test', i['file_name']))]
print(len(d['images']), 'images,', len(missing), 'missing', missing[:5])"
```

Expected: `14018 images, 0 missing []`. If files are missing, stop and report which; the fallback is generating the images from xView with the AI-TOD toolkit.

- [ ] **Step 6: Samples on the pod**

```bash
cd /workspace/code/tiny-object-detection && source /workspace/envs/env-modern/bin/activate
mkdir -p /workspace/outputs/samples
python scripts/common/sample.py /workspace/data/coco/annotations/instances_val2017.json --n 50 --seed 0 --dense-share 0 --out /workspace/outputs/samples/coco-val.json
python scripts/common/sample.py /workspace/data/ai-tod-v2/annotations/aitodv2_test.json --n 50 --seed 0 --dense-share 0.5 --out /workspace/outputs/samples/aitod-v2-test.json
```

Expected: `50 images -> ...` twice. The AI-TOD sample must equal the one made on the Mac in Task 4 (same seed): compare the `image_ids` lists.

---

### Task 13: Smoke tests on the pod

- [ ] **Step 1: 20 COCO images through each model** (`--limit 20`, run names `smoke-coco`)

```bash
for spec in "centernet-resdcn18 resdcn_18 ctdet_coco_resdcn18.pth" \
            "centernet-resdcn101 resdcn_101 ctdet_coco_resdcn101.pth" \
            "centernet-dla34 dla_34 ctdet_coco_dla_2x.pth" \
            "centernet-hourglass104 hourglass ctdet_coco_hg.pth"; do
  set -- $spec
  python scripts/inference/run_centernet.py --centernet /workspace/code/CenterNet --model $1 --arch $2 \
    --weights /workspace/checkpoints/$1/$3 \
    --ann /workspace/data/coco/annotations/instances_val2017.json \
    --images /workspace/data/coco/val2017 --target coco --K 100 \
    --run smoke-coco --outputs /workspace/outputs --limit 20 --overwrite
done
python scripts/inference/run_mmdet.py --family cornernet --model cornernet-hourglass104 \
  --config /workspace/code/mmdetection/configs/cornernet/cornernet_hourglass104_8xb6-210e-mstest_coco.py \
  --weights /workspace/checkpoints/cornernet-hourglass104/cornernet_hourglass104_mstest_8x6_210e_coco_20200825_150618-79b44c30.pth \
  --ann /workspace/data/coco/annotations/instances_val2017.json --images /workspace/data/coco/val2017 \
  --target coco --K 100 --run smoke-coco --outputs /workspace/outputs --limit 20 --overwrite
python scripts/inference/run_mmdet.py --family centernet_update --model centernet-update-r50-fpn \
  --config /workspace/code/mmdetection/configs/centernet/centernet-update_r50-caffe_fpn_ms-1x_coco.py \
  --weights /workspace/checkpoints/centernet-update-r50-fpn/centernet-update_r50-caffe_fpn_ms-1x_coco_20230512_203845-8306baf2.pth \
  --ann /workspace/data/coco/annotations/instances_val2017.json --images /workspace/data/coco/val2017 \
  --target coco --K 100 --run smoke-coco --outputs /workspace/outputs --limit 20 --overwrite
```

Expected: each run logs `20/20 images` and `done: N detections` with N > 0. Then, for each smoke run, check its boxes against the first 20 images' ground truth: write a 20-image annotation subset and score it.

```bash
python -c "
import json
d = json.load(open('/workspace/data/coco/annotations/instances_val2017.json'))
ids = {i['id'] for i in d['images'][:20]}
d['images'] = d['images'][:20]; d['annotations'] = [a for a in d['annotations'] if a['image_id'] in ids]
json.dump(d, open('/workspace/data/coco/annotations/val2017_first20.json', 'w'))"
for m in centernet-resdcn18 centernet-resdcn101 centernet-dla34 centernet-hourglass104 cornernet-hourglass104 centernet-update-r50-fpn; do
  python scripts/evaluation/evaluate.py --ann /workspace/data/coco/annotations/val2017_first20.json \
    --pred /workspace/outputs/$m/smoke-coco/predictions.json --kind coco \
    --out /workspace/outputs/$m/smoke-coco/scores.json | head -1
done
```

Expected: AP clearly above 0 for every model (roughly near the published AP; 20 images vary a lot). AP ≈ 0 for the three DCN models only would point at the DCN patch: stop and use the fallback from the spec (a DCNv2 fork that builds on current PyTorch).

- [ ] **Step 2: 1× vs 2× consistency on AI-TOD** — the boxes must come back in original pixels at both scales.

```bash
for s in 1 2; do
  python scripts/inference/run_centernet.py --centernet /workspace/code/CenterNet --model centernet-dla34 --arch dla_34 \
    --weights /workspace/checkpoints/centernet-dla34/ctdet_coco_dla_2x.pth \
    --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json --images /workspace/data/ai-tod-v2/images/test \
    --target aitod --K 1500 --scale $s --run smoke-aitod-${s}x --outputs /workspace/outputs --limit 50 --overwrite
  python scripts/inference/run_mmdet.py --family cornernet --model cornernet-hourglass104 \
    --config /workspace/code/mmdetection/configs/cornernet/cornernet_hourglass104_8xb6-210e-mstest_coco.py \
    --weights /workspace/checkpoints/cornernet-hourglass104/cornernet_hourglass104_mstest_8x6_210e_coco_20200825_150618-79b44c30.pth \
    --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json --images /workspace/data/ai-tod-v2/images/test \
    --target aitod --K 1500 --scale $s --run smoke-aitod-${s}x --outputs /workspace/outputs --limit 50 --overwrite
done
python -c "
import json
for m in ['centernet-dla34', 'cornernet-hourglass104']:
    for s in ['1x', '2x']:
        p = json.load(open(f'/workspace/outputs/{m}/smoke-aitod-{s}/predictions.json'))
        top = [r for r in p if r['score'] > 0.3]
        xs = [r['bbox'][0] + r['bbox'][2] for r in top]
        print(m, s, len(p), 'dets;', len(top), 'above 0.3; max x2 =', max(xs) if xs else None)"
```

Expected: at both scales, `max x2` ≤ 800 (boxes in original 800-px pixels). A 2× run with `max x2` near 1,600 means boxes weren't scaled back: stop and fix before Task 15.

- [ ] **Step 3: Look at one sample heatmap PNG** from `smoke-aitod-1x/internals/` (copy it out, or open it in the pod's Jupyter). The bright spots should sit where vehicles are.

---

### Task 14: COCO reproduction

- [ ] **Step 1: Full COCO val runs** — the command from Task 13 Step 1 without `--limit` and `--overwrite`, run name `coco-val`, plus `--sample /workspace/outputs/samples/coco-val.json`, started detached (`nohup ... > /workspace/outputs/<model>-coco.out 2>&1 &`), one model at a time.

- [ ] **Step 2: Score each run**

```bash
for m in centernet-resdcn18 centernet-resdcn101 centernet-dla34 centernet-hourglass104 cornernet-hourglass104 centernet-update-r50-fpn; do
  python scripts/evaluation/evaluate.py --ann /workspace/data/coco/annotations/instances_val2017.json \
    --pred /workspace/outputs/$m/coco-val/predictions.json --kind coco \
    --out /workspace/outputs/$m/coco-val/scores.json | head -1
done
```

Expected AP (no flip): resdcn18 28.1, resdcn101 34.6, dla34 37.4, hourglass104 40.3, centernet-update 40.2, each within 0.4. CornerNet without flip has no number in MMDetection's model table; a comment in its `corner_head.py` mentions 40.4–40.6 on COCO val without flip, so use that as a rough check.

- [ ] **Step 3: CornerNet with flip, MMDetection's own command**

```bash
cd /workspace/code/mmdetection
python tools/test.py configs/cornernet/cornernet_hourglass104_8xb6-210e-mstest_coco.py \
  /workspace/checkpoints/cornernet-hourglass104/cornernet_hourglass104_mstest_8x6_210e_coco_20200825_150618-79b44c30.pth \
  --tta --work-dir /workspace/outputs/cornernet-hourglass104/coco-val-flip \
  --cfg-options test_dataloader.dataset.data_root=/workspace/data/coco/ \
  test_evaluator.ann_file=/workspace/data/coco/annotations/instances_val2017.json
```

Expected: `bbox_mAP: 0.412` (±0.004). The config defines `tta_model` and
`tta_pipeline` (flip), which `--tta` uses.

- [ ] **Step 4: CenterNet flip, one model** — DLA-34 with `--flip`, run name `coco-val-flip`. Expected 39.2 ± 0.4.

- [ ] **Step 5: Report** the table of published vs ours to the user. Any miss stops that model's AI-TOD runs until explained.

---

### Task 15: AI-TOD-v2 runs

- [ ] **Step 1: For each of the 6 models, two runs**: `--target aitod --K 1500 --scale 1 --run aitod-test-1x-k1500` and `--scale 2 --run aitod-test-2x-k1500`, with `--sample /workspace/outputs/samples/aitod-v2-test.json`, ann `/workspace/data/ai-tod-v2/annotations/aitodv2_test.json`, images `/workspace/data/ai-tod-v2/images/test`. Detached, one at a time.

- [ ] **Step 2: Score with cocoapi-aitod**

```bash
for m in centernet-resdcn18 centernet-resdcn101 centernet-dla34 centernet-hourglass104 cornernet-hourglass104 centernet-update-r50-fpn; do
  for r in aitod-test-1x-k1500 aitod-test-2x-k1500; do
    python scripts/evaluation/evaluate.py --ann /workspace/data/ai-tod-v2/annotations/aitodv2_test.json \
      --pred /workspace/outputs/$m/$r/predictions.json --kind aitod \
      --out /workspace/outputs/$m/$r/scores.json | head -3
  done
done
```

- [ ] **Step 3: One flip run** on the model and scale with the best AP: CenterNet models with `--flip`; CornerNet with `tools/test.py --tta` and the same pipeline change (if CornerNet is best, write that command into `docs/baseline-runs.md` when running it).

- [ ] **Step 4: Copy results to the Mac** — USER STEP. `predictions.json`, `scores.json`, `settings.json`, `run.log` and `internals/` of every run (small). The RunPod tools can't move files; the user runs `runpodctl send /workspace/outputs` on the pod and `runpodctl receive <code>` in the repo folder on the Mac (lands in `outputs/`).

- [ ] **Step 5: Stop the pod** (keep the network volume for part 2) — needs the user's go-ahead.

---

### Task 16: FiftyOne viewer

**Files:**
- Create: `scripts/evaluation/fiftyone_view.py`

- [ ] **Step 1: Write `scripts/evaluation/fiftyone_view.py`**

```python
"""Browse baseline runs in FiftyOne (on the Mac).

Builds (or reuses) a persistent FiftyOne dataset from a COCO-format annotation
file and its images, adds each run's predictions.json as its own field, runs
FiftyOne's COCO-style evaluation on it (every box marked as a hit, false alarm
or miss; eval key = field name), and attaches saved heatmaps as Heatmap
fields and their peaks as keypoints. Then opens the FiftyOne app.
FiftyOne's numbers are for browsing; reported numbers come from scores.json.

Usage:
  .venv/bin/python scripts/evaluation/fiftyone_view.py --name aitod-v2-test \
      --ann ../datasets/ai-tod-v2/aitodv2_test.json --images <test image folder> \
      outputs/centernet-dla34/aitod-test-1x-k1500 outputs/cornernet-hourglass104/aitod-test-1x-k1500
  add --rebuild to start the dataset again.
"""
import argparse
import glob
import json
import os
import re

import numpy as np


def field_name(run_dir):
    model = os.path.basename(os.path.dirname(os.path.normpath(run_dir)))
    run = os.path.basename(os.path.normpath(run_dir))
    return re.sub(r"[^0-9a-zA-Z_]", "_", f"{model}__{run}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("runs", nargs="+", help="run folders outputs/<model>/<run>")
    args = p.parse_args()

    import fiftyone as fo
    import fiftyone.utils.coco as fouc

    if args.rebuild and fo.dataset_exists(args.name):
        fo.delete_dataset(args.name)
    if fo.dataset_exists(args.name):
        ds = fo.load_dataset(args.name)
    else:
        ds = fo.Dataset.from_dir(dataset_type=fo.types.COCODetectionDataset,
                                 data_path=args.images, labels_path=args.ann,
                                 label_types="detections", label_field="gt",
                                 include_id=True, name=args.name)
        ds.persistent = True
    with open(args.ann) as f:
        categories = json.load(f)["categories"]

    for run_dir in args.runs:
        field = field_name(run_dir)
        if ds.has_sample_field(field):
            ds.delete_sample_field(field)
        fouc.add_coco_labels(ds, field, os.path.join(run_dir, "predictions.json"),
                             categories, label_type="detections", coco_id_field="gt_id")
        ds.evaluate_detections(field, gt_field="gt", eval_key=field, method="coco",
                               compute_mAP=False)

        by_coco_id = {s["gt_id"]: s for s in ds.select_fields("gt_id")}
        for npz in glob.glob(os.path.join(run_dir, "internals", "*.npz")):
            image_id = int(os.path.basename(npz)[:-4])
            data = np.load(npz)
            sample = ds[by_coco_id[image_id].id]
            for name in [k for k in data.files if k != "meta" and not k.endswith("_peaks")]:
                maps = data[name].astype(np.float32)
                sample[f"{field}__{name}"] = fo.Heatmap(map=maps.max(axis=0), range=[0, 1])
                peaks = data[f"{name}_peaks"]
                h, w = maps.shape[1:]
                sample[f"{field}__{name}_peaks"] = fo.Keypoints(keypoints=[
                    fo.Keypoint(points=[((c + 0.5) / w, (r + 0.5) / h)],
                                confidence=[float(s)], label=str(int(ch)))
                    for ch, r, c, s in peaks])
            sample.save()
        print(f"{field}: added")

    session = fo.launch_app(ds)
    session.wait()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Check the COCO-id field name** that `include_id=True` creates in this FiftyOne version (the script assumes `gt_id`).

Run: `.venv/bin/python -c "import fiftyone as fo, fiftyone.zoo as foz; print(fo.__version__)"` and, on a 5-image COCO subset, `fo.Dataset.from_dir(..., include_id=True).get_field_schema()`.
Expected: a field `gt_id`. If FiftyOne names it differently (e.g. `coco_id`), change both uses in the script.

- [ ] **Step 3: Open the AI-TOD runs** (needs the AI-TOD test images on the Mac: copy them from the pod with `runpodctl`, or download them on the Mac — USER STEP, with the size stated)

Run the usage command from the docstring with all `aitod-test-1x-k1500` runs.
Expected: the app opens; each sample shows `gt` and one field per run, boxes coloured by the eval result, and heatmap fields on the 50 sample images.

- [ ] **Step 4: Commit (after the user's go-ahead)**

```bash
git add scripts/evaluation/fiftyone_view.py
git commit -m "feat: FiftyOne viewer for baseline runs"
```

---

### Task 17: Visual checks

- [ ] **Step 1:** For each model, look at 10 AI-TOD-v2 images in FiftyOne (5 from the dense half of the sample), before any AI-TOD number goes into the notes. Note what the misses look like (too small, crowded, wrong class).
- [ ] **Step 2: Motorcycle check** (spec, section 2): filter `gt` to `vehicle` on 20 images. If many vehicles look like motorcycles, tell the user and ask whether to add COCO motorcycle (4) to the mapping. The runs keep only mapped detections, so that change means re-running the AI-TOD runs.
- [ ] **Step 3: Duplicate boxes:** report FiftyOne's false-positive count per run (several COCO classes map to vehicle, so one object can get two boxes), as the spec says.

---

### Task 18: Documentation

**Files:**
- Create: `docs/baseline-runs.md`, `models/cornernet-hourglass104/{README,about,results}.md`, `models/centernet-resdcn18/{README,about,results}.md`, `models/centernet-resdcn101/{README,about,results}.md`
- Modify: `models/centernet-dla34/README.md`, `models/centernet-hourglass104/README.md`, `models/centernet-update-r50-fpn/README.md`, each model's `results.md`, `models/README.md`, `CLAUDE.md` (hardware line: A40, if the user agrees)

- [ ] **Step 1: `docs/baseline-runs.md`** with: pod setup (Tasks 11–12 commands), data layout, the class mapping (link to `scripts/common/classes.py`), the run list with exact commands, the CornerNet `--tta` command, how to open runs in FiftyOne, and one summary table (COCO: published vs ours; AI-TOD-v2: AP, AP50, AP_vt, AP_t, AP_s, AP_m at 1× and 2×), every number linked to its `scores.json` run name.
- [ ] **Step 2:** One row per run in each model's `results.md`. Each model README gets the run commands and, for CenterNet, the DCN patch (link to `scripts/patches/centernet_dcn_v2.py`). Every command comes from this plan or the model's own docs, with a link, as `models/README.md` requires.
- [ ] **Step 3: Commit (after the user's go-ahead)**

```bash
git add docs/baseline-runs.md models/ CLAUDE.md
git commit -m "docs: baseline runs, group A"
```

- [ ] **Step 4:** Ask the user whether to open a PR into `main` (`refs` the model-selection issue).

---

## After part 1

Write the part 2 plan (group B: TTFNet-GA ×2, RFLA, DQ-DETR) using what part 1 taught about the pod, the data layout and the runners. Part 2 adds a `native` target to `to_records` (models that already predict AI-TOD classes) and one environment per repository.
