# Dome-DETR-L: our results

One row per run. Raw outputs go in `outputs/dome-detr-l/<run name>/`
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
| `aitod-test-repo-cfg` | `aitod-l-best.pth` ([README](https://github.com/RicePasteM/Dome-DETR)) | RTX 4090, PyTorch 2.4, the repo's own test config and evaluation entry point (up to 1,500 queries per image); predictions also written for our scorer | 34.7 | 68.8 | 30.4 | 20.0 | 35.5 | 39.4 | 47.2 | 34.7 AP ([README](https://github.com/RicePasteM/Dome-DETR)); 34.6 AP, 19.0 AP_vt ([paper](https://arxiv.org/abs/2505.05741), Table 1) | matches. The repo's own evaluator printed 34.7 too. AR@1500 51.3; oLRP 69.2 |

At up to 100 detections per image instead of 1,500, AP is 32.3.

AP per class (all sizes; number of test objects in brackets): airplane
(854) 48.7, bridge (802) 23.5, storage-tank (6,089) 46.2, ship (18,945)
60.9, swimming-pool (465) 25.9, vehicle (332,603) 39.0, person (16,029)
22.8, wind-mill (334) 10.9.

Speed: 14.0 images per second over the whole run, which includes the
repo's own evaluation and a GPU shared with other runs, so it is not the
model's speed.

Parameters: 34.03 M counted in the checkpoint by
[`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py), against 33.4 M
in the README; the difference is **TBD**.
