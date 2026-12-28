# CenterNet with Hourglass-104: our results

One row per run. Raw outputs go in `outputs/centernet-hourglass104/<run name>/`
(not tracked by git). How to run the model: [README.md](README.md).

For each run, write down:
- **Run:** a short name, also used as the folder name in `outputs/`
- **Weights:** where the checkpoint came from (a download link, or the run that trained it)
- **Setup:** anything that differs from the README (PyTorch version, config or test options, GPU, detections kept)

## COCO val 2017

COCO size bins use mask area (COCO's definition of "small" is under 32² px).

| Run | Weights | Setup | AP | AP50 | AP75 | AP_S | AP_M | AP_L | Expected | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| `coco-val` | official `ctdet_coco_hg` ([model zoo](https://github.com/xingyizhou/CenterNet/blob/master/readme/MODEL_ZOO.md)) | RTX 4090, PyTorch 2.1; `--keep_res`, no flip, top 100 | 40.0 | 58.6 | 43.5 | 22.9 | 43.9 | 53.0 | 40.3 AP, no augmentation ([model zoo](https://github.com/xingyizhou/CenterNet/blob/master/readme/MODEL_ZOO.md)) | 0.3 below, within the 0.4 band |

## AI-TOD-v2 test

AI-TOD size bins use box size √(w·h): very tiny under 8 px, tiny 8–16 px,
small 16–32 px, medium 32 px and up (cocoapi-aitod's medium bin has no upper
limit). Scored with `scripts/evaluation/evaluate.py`: all classes with cocoapi-aitod,
the 4 mapped classes with faster-coco-eval-aitod, which gives the same
numbers; rows from `scripts/evaluation/collect_scores.py`.

A COCO model can only predict 4 of the 8 AI-TOD-v2 classes (airplane, ship,
vehicle, person; see `scripts/common/classes.py`), so the "all classes"
AP averages in four zeros. The "4 mapped classes" row averages over those
four only (`evaluate.py --cat-ids 0 3 5 6`). Up to 1,500 detections per
image.

| Run | Weights | Setup | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | Expected | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `aitod-test-1x-k1500`, all classes | same | 800×800 as is, K = 1,500, no flip | 1.3 | 3.3 | 0.6 | 0.2 | 1.5 | 3.0 | 6.3 | none published | AR@1500 5.3 |
| `aitod-test-1x-k1500`, 4 mapped classes | same | same | 2.6 | 6.7 | 1.3 | 0.5 | 2.9 | 6.1 | 11.1 | none published | AR@1500 10.5; best group A model |

AP per class on the 4 mapped classes (`aitod-test-1x-k1500`, all sizes):
airplane 0.6, ship 0.4, vehicle 2.2, person 7.2.
