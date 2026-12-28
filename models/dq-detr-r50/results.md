# DQ-DETR (ResNet-50): our results

One row per run. Raw outputs go in `outputs/dq-detr-r50/<run name>/`
(not tracked by git). How to run the model: [README.md](README.md).

For each run, write down:
- **Run:** a short name, also used as the folder name in `outputs/`
- **Weights:** where the checkpoint came from (a download link, or the run that trained it)
- **Setup:** anything that differs from the README (PyTorch version, test options, GPU)

## AI-TOD-v2 test

AI-TOD size bins use box size √(w·h): very tiny under 8 px, tiny 8–16 px,
small 16–32 px, medium 32 px and up (the evaluator's medium bin has no upper
limit). Scored with `scripts/evaluation/evaluate.py --kind aitod-fast`, which gives the
same numbers as cocoapi-aitod; rows from `scripts/evaluation/collect_scores.py`. The
model predicts the 8 AI-TOD-v2 classes itself and was trained on AI-TOD-v2
trainval, so these numbers are comparable to published ones.

| Run | Weights | Setup | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | Expected | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `aitod-test-repo-cfg` | `dqdetr_best305.pth` ([README](https://github.com/hoiliu-0801/DQ-DETR)) | RTX 4090, PyTorch 2.4, numpy 1.26, the repo's `config/DQ_5scale.py` and `main_aitod.py --eval` (300 to 1,500 queries per image, chosen by its counting module) | 30.5 | 69.2 | 22.6 | 15.2 | 30.9 | 36.8 | 45.5 | 30.5 AP, 15.2 AP_vt ([README](https://github.com/hoiliu-0801/DQ-DETR)); 30.2 AP ([paper](https://arxiv.org/abs/2404.03507)) | matches the README. AR@1500 46.4; oLRP 72.7 |

The repo's own evaluation crashed after the last image: cocoapi-aitod's
`accumulate()` uses `np.float`, which numpy removed in 1.24. All 14,018
images had been run, and the predictions file was complete except for its
closing bracket, which we added (5,632,000 detections, at most 1,500 per
image, all 8 classes). So there is no repo-printed AP for this run; the
row above is our scorer's. `scripts/inference/run_detr.py` now restores `np.float`
and keeps the predictions if the repo's code fails.

At up to 100 detections per image instead of 1,500, AP is 28.4.

AP per class (all sizes; number of test objects in brackets): airplane
(854) 41.5, bridge (802) 23.5, storage-tank (6,089) 43.0, ship (18,945)
44.3, swimming-pool (465) 24.9, vehicle (332,603) 33.0, person (16,029)
18.9, wind-mill (334) 15.1.

Speed: 3.6 images per second over the whole run, which includes the
repo's own evaluation running on the CPU and a GPU shared with other runs,
so it is not the model's speed.

Parameters: 60.46 M counted in the checkpoint by
[`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py).
