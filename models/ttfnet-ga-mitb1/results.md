# TTFNet-GA with MiT-B1: our results

One row per run. Raw outputs go in `outputs/ttfnet-ga-mitb1/<run name>/`
(not tracked by git). How to run the model: [README.md](README.md).

For each run, write down:
- **Run:** a short name, also used as the folder name in `outputs/`
- **Weights:** where the checkpoint came from (a download link, or the run that trained it)
- **Setup:** anything that differs from the README (PyTorch version, test options, GPU)

## AI-TOD test, v2 and v1 labels

AI-TOD size bins use box size √(w·h): very tiny under 8 px, tiny 8–16 px,
small 16–32 px, medium 32 px and up (the evaluator's medium bin has no upper
limit). Scored with `scripts/evaluation/evaluate.py --kind aitod-fast`, which gives the
same numbers as cocoapi-aitod; rows from `scripts/evaluation/collect_scores.py`. AP is
at up to 1,500 detections per image (the AI-TOD evaluator's largest limit);
"AP@100" keeps only the 100 best per image.

The weights were trained on AI-TOD **v1** train, and the published number
is on the v1 **val** split at 100 detections per image (the training log
shipped with the weights: `AP @[ IoU=0.50:0.95 | area= all | maxDets=100 ]`;
see [about.md](about.md)). We have only the test images, so no row below
reproduces it exactly; the v1-test row at AP@100 is the nearest check. The
v1 test labels are `aitod_test_v1_1.0.json`, from the Google Drive
linked in the [AI-TOD repository](https://github.com/jwwangchn/AI-TOD); v1
and v2 share the same test images.

Setup for every row: RTX 4090, PyTorch 1.10, the repo's MMDetection 2.19
fork with a patch that skips two rotated-box ops it doesn't use for
horizontal boxes ([`scripts/patches/ga_mmdet_ops_init.py`](../../scripts/patches/ga_mmdet_ops_init.py)).
"repo config" is the released test config (score threshold 0.01, NMS IoU
0.65, 1,000 boxes before NMS, 300 kept); "K1500" keeps 3,000 before NMS and
1,500 after.

| Run | Weights | Labels | Setup | AP | AP@100 | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AR@1500 | Expected | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `aitod-test-repo-cfg` | `iter_140000.pth` ([GaussianAssignment](https://github.com/zf020114/GaussianAssignment)) | v2 | repo config | 25.7 | 24.2 | 54.8 | 20.5 | 12.1 | 26.7 | 27.9 | 36.6 | 36.9 | 24.2 AP, 10.4 AP_vt on v1 val ([README](https://github.com/zf020114/GaussianAssignment)) | no published v2 number; the labels it was not trained on |
| `aitod-test-k1500` | `iter_140000.pth` ([GaussianAssignment](https://github.com/zf020114/GaussianAssignment)) | v2 | K1500 | 26.1 | 24.2 | 55.6 | 20.7 | 12.4 | 27.0 | 28.2 | 36.9 | 38.3 | 24.2 AP, 10.4 AP_vt on v1 val ([README](https://github.com/zf020114/GaussianAssignment)) | 1,500 boxes instead of 300: +0.4–0.5 AP, mostly vehicles |
| `aitodv1-test-repo-cfg` | `iter_140000.pth` ([GaussianAssignment](https://github.com/zf020114/GaussianAssignment)) | v1 | repo config | 27.6 | 26.1 | 57.8 | 22.6 | 13.3 | 28.0 | 31.4 | 36.9 | 39.7 | 24.2 AP, 10.4 AP_vt on v1 val ([README](https://github.com/zf020114/GaussianAssignment)) | nearest check of the published number (which is on val) |

AP per class, v2 test, repo config (number of test objects in brackets):
airplane (854) 30.9, bridge (802) 19.5, storage-tank (6,089) 38.4, ship
(18,945) 48.7, swimming-pool (465) 20.8, vehicle (332,603) 27.5, person
(16,029) 12.3, wind-mill (334) 7.5.

Speed: about 31–36 images per second during the runs, on a GPU shared with
other runs, so not the model's speed. Parameters: 13.76 M counted in the
checkpoint by [`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py).
