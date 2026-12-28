# CenterNet Update with ResNet-50 and FPN: our results

One row per run. Raw outputs go in `outputs/centernet-update-r50-fpn/<run name>/`
(not tracked by git). How to run the model: [README.md](README.md).

For each run, write down:
- **Run:** a short name, also used as the folder name in `outputs/`
- **Weights:** where the checkpoint came from (a download link, or the run that trained it)
- **Setup:** anything that differs from the README (PyTorch version, test options, GPU)

## COCO val 2017

COCO size bins use mask area (COCO's definition of "small" is under 32² px).

| Run | Weights | Setup | AP | AP50 | AP75 | AP_S | AP_M | AP_L | Expected | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| `coco-val` | `centernet-update_r50-caffe_fpn_ms-1x_coco_20230512_203845-8306baf2.pth` ([MMDetection](https://github.com/open-mmlab/mmdetection/tree/main/configs/centernet)) | RTX 4090, MMDetection 3.3, its test config (1333×800), top 100 | 40.2 | 58.3 | 43.9 | 23.4 | 44.8 | 51.6 | 40.2 AP ([MMDetection](https://github.com/open-mmlab/mmdetection/tree/main/configs/centernet)) | matches |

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
| `aitod-test-1x-k1500`, all classes | same | 800×800 as is (no resize), up to 1,500 detections | 0.7 | 1.5 | 0.5 | 0.1 | 0.5 | 1.4 | 5.6 | none published | AR@1500 3.2 |
| `aitod-test-1x-k1500`, 4 mapped classes | same | same | 1.4 | 3.1 | 1.0 | 0.3 | 1.1 | 2.8 | 9.8 | none published | AR@1500 6.5 |

AP per class on the 4 mapped classes (`aitod-test-1x-k1500`, all sizes):
airplane 1.1, ship 0.8, vehicle 1.3, person 2.3.
