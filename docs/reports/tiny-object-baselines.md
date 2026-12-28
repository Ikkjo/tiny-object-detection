# Tiny-object detection: baselines and next steps

Report for the team. Runs made 20–22 December 2026. How each run was made:
[baseline-runs.md](../baseline-runs.md); per-model details and sources:
[`models/`](../../models/).

AP is in percent. *(est.)* marks a number we derived, not measured or
published; **TBD** marks something not yet checked.

## Summary

- **COCO-trained point detectors don't find tiny objects.** Six COCO models
  (CenterNet with 4 backbones, CornerNet, CenterNet Update) reproduce their
  published COCO numbers on our setup, then score 0.6–1.3 AP on AI-TOD-v2
  test. Even in the 4 classes COCO has, they find under 11% of the objects.
- **Detectors trained on AI-TOD do.** Dome-DETR-L scores 34.7 AP and DQ-DETR
  30.5, both exactly their published numbers. TTFNet-GA, the only
  point-based (CenterNet-family) detector with AI-TOD weights, scores
  25.4–25.7 although it was trained on the older v1 labels: level with the
  best published assignment-rule detector (25.7).
- **Every model is weakest on the smallest objects:** under 8 px each scores
  less than half its AP on objects of 32 px and up.
- **Nobody has published CenterNet trained on AI-TOD-v2.** We can fill that
  gap cheaply, and it gives the reference every later change is measured
  against.
- **Proposal:** train CenterNet DLA-34 on AI-TOD-v2 with only the settings
  fixed, then change one part at a time. [Decisions for the team](#7-decisions-for-the-team).

## 1. What we ran

Inference only, no training, on one rented RTX 4090:

- **Group A, COCO weights:** CenterNet (ResNet-18, ResNet-101, DLA-34,
  Hourglass-104), CornerNet Hourglass-104, CenterNet Update R-50. First on
  COCO val to check our setup, then on AI-TOD-v2 test with COCO classes
  mapped (car/bus/truck → vehicle, boat → ship, person, airplane). This
  shows how detectors that never saw aerial images cope; it is not
  comparable with published AI-TOD-v2 results.
- **Group B, trained on AI-TOD by their authors:** Dome-DETR-L, DQ-DETR,
  TTFNet-GA (DarkNet-53 and MiT-B1). The real tiny-object baselines.

**Our setup reproduces published numbers:**

| Model | Ours | Published |
|---|---|---|
| CenterNet DLA-34, COCO val (with flip) | 37.4 (39.1) | 37.4 (39.2) |
| CenterNet Hourglass-104 / ResNet-101 / ResNet-18, COCO val | 40.0 / 34.6 / 28.0 | 40.3 / 34.6 / 28.1 |
| CenterNet Update R-50, COCO val | 40.2 | 40.2 |
| CornerNet Hourglass-104, COCO val, flip | 41.9 | 41.2 |
| Dome-DETR-L, AI-TOD-v2 test | 34.7 | 34.7 (README), 34.6 (paper) |
| DQ-DETR, AI-TOD-v2 test | 30.5 | 30.5 (README), 30.2 (paper) |

Published numbers: [CenterNet model zoo](https://github.com/xingyizhou/CenterNet/blob/master/readme/MODEL_ZOO.md),
MMDetection ([CenterNet](https://github.com/open-mmlab/mmdetection/tree/main/configs/centernet),
[CornerNet](https://github.com/open-mmlab/mmdetection/tree/main/configs/cornernet)),
[Dome-DETR](https://github.com/RicePasteM/Dome-DETR) ([paper](https://arxiv.org/abs/2505.05741)),
[DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR) ([paper](https://arxiv.org/abs/2404.03507)).
Our fast AI-TOD scorer gives the same 19 numbers as the official one
(largest difference 3e-17 on a run with 8.1 million detections).

## 2. Why AI-TOD-v2

It is the benchmark recent tiny-object methods report on (NWD-RKA, RFLA,
DQ-DETR, Dome-DETR, ScaleBridge-Det;
[aerial-papers.md](../literature/aerial-papers.md)), and almost every object
in it is tiny.

| | COCO 2017 | AI-TOD-v2 |
|---|---|---|
| Images | 118k train, 5k val | 11,214 train, 2,804 val, 14,018 test |
| Median object size | 56 px | 11.8 px |
| Objects under 16 px / under 8 px | 12.6% / 3.0% | 85.9% / 12.4% |
| Objects per image | 7.7 on average | 26.8 on average, up to 2,667 |
| Classes | 80 everyday classes | 8 seen from above; 88% vehicles |

Sources: [aerial-dataset.md](../datasets/aerial-dataset.md) (our counts,
which match the [AI-TOD-v2 paper](https://arxiv.org/abs/2206.13996)),
[reference-benchmark.md](../datasets/reference-benchmark.md).

## 3. Results on AI-TOD-v2 test

**Reading the columns.** AP averages over IoU 0.50–0.95; AP50 accepts loose
boxes, AP75 needs tight ones. Size bins use √(w·h): very tiny (vt) under
8 px, tiny (t) 8–16, small (s) 16–32, medium (m) 32 and up. AR@1500 is the
share of objects found at all, with up to 1,500 detections per image.

**Trained on AI-TOD (group B),** all 8 classes:

| Model | Kind | AP | AP50 | AP75 | AP_vt | AP_t | AP_s | AP_m | AR@1500 |
|---|---|---|---|---|---|---|---|---|---|
| Dome-DETR-L | DETR | **34.7** | 68.8 | 30.4 | 20.0 | 35.5 | 39.4 | 47.2 | 51.3 |
| DQ-DETR | DETR | 30.5 | 69.2 | 22.6 | 15.2 | 30.9 | 36.8 | 45.5 | 46.4 |
| TTFNet-GA MiT-B1 | point-based, transformer backbone | 25.7 | 54.8 | 20.5 | 12.1 | 26.7 | 27.9 | 36.6 | 36.9 |
| TTFNet-GA DarkNet-53 | point-based, CNN backbone | 25.4 | 54.7 | 20.8 | 10.3 | 26.4 | 29.1 | 35.7 | 37.2 |

Each ran with its repository's test settings. TTFNet-GA keeps 300 boxes by
default; keeping 1,500 adds 0.4–0.5 AP. Its weights were trained on AI-TOD
**v1** labels and its published numbers (21.8 and 24.2) are on v1 **val**,
per the training logs shipped with the weights, so no published v2 test
number exists to check against. On the v1 test labels it scores 1–2 AP
higher than on v2.

**COCO weights (group A, zero-shot).** "4 classes" averages only the classes
a COCO model can predict (airplane, ship, vehicle, person); the other
columns are on those 4.

| Model | AP, 8 classes | AP, 4 classes | AP_vt | AP_m | AR@1500 |
|---|---|---|---|---|---|
| CenterNet Hourglass-104 | 1.3 | 2.6 | 0.5 | 11.1 | 10.5 |
| CenterNet DLA-34 | 1.0 | 2.1 | 0.4 | 12.2 | 9.5 |
| CornerNet Hourglass-104 | 1.0 | 2.0 | 0.3 | 11.1 | 8.6 |
| CenterNet Update R-50 | 0.7 | 1.4 | 0.3 | 9.8 | 6.5 |
| CenterNet ResNet-101 | 0.7 | 1.3 | 0.2 | 10.7 | 6.2 |
| CenterNet ResNet-18 | 0.6 | 1.1 | 0.2 | 9.5 | 5.9 |

**Size** (parameters, counted from the weights by
[`count_params.py`](../../scripts/evaluation/count_params.py)): TTFNet-GA
MiT-B1 13.8 M, CenterNet ResNet-18 14.4 M, DLA-34 20.2 M, CenterNet Update
32.3 M, Dome-DETR-L 34.0 M, CenterNet ResNet-101 49.7 M, TTFNet-GA
DarkNet-53 51.5 M, DQ-DETR 60.5 M, CenterNet Hourglass-104 191.3 M,
CornerNet 201.0 M. Speed is **TBD**.

## 4. Where the models fail, and why we think so

**What the numbers show:**

- **COCO models miss tiny objects outright:** at most 10.5% of objects get a
  detection at all. Person transfers best (2.3–7.2 AP) and ship worst
  (0.1–0.8).
- **Every model gets worse as objects get smaller** (AP_vt vs AP_m above).
  Recall too: Dome-DETR-L finds 32.5% of very tiny objects and 60.9% of
  medium ones.
- **Found objects often get boxes that are a little off.** AP50 is two to
  three times AP75. On a 12 px object, a box 2 px off sideways has IoU 0.71
  *(est.)* and fails at 0.75. DQ-DETR equals Dome-DETR-L at AP50 (69.2 vs
  68.8) but trails at AP75 (22.6 vs 30.4): their gap is box accuracy.
- **TTFNet-GA mainly misses objects:** its false-negative error (oLRP) is
  49.0 vs 31.8 for Dome-DETR-L, while localisation and false-positive errors
  are close.
- **Per class**, person and wind-mill are hardest for every model:

  | AP | airplane | bridge | storage-tank | ship | swimming-pool | vehicle | person | wind-mill |
  |---|---|---|---|---|---|---|---|---|
  | Objects in test | 854 | 802 | 6,089 | 18,945 | 465 | 332,603 | 16,029 | 334 |
  | Dome-DETR-L | 48.7 | 23.5 | 46.2 | 60.9 | 25.9 | 39.0 | 22.8 | 10.9 |
  | DQ-DETR | 41.5 | 23.5 | 43.0 | 44.3 | 24.9 | 33.0 | 18.9 | 15.1 |
  | TTFNet-GA MiT-B1 | 30.9 | 19.5 | 38.4 | 48.7 | 20.8 | 27.5 | 12.3 | 7.5 |
  | TTFNet-GA DarkNet-53 | 31.0 | 20.1 | 38.0 | 44.1 | 19.6 | 29.0 | 13.3 | 8.5 |

**Why, for CenterNet** (measured on the dataset and the code, not yet tested
by experiments; [problems note](../literature/centernet-tiny-object-problems.md)):

1. **A tiny object is about 3 grid cells wide.** CenterNet predicts on a
   grid 4× coarser than the image; a COCO object covers about 11 cells
   *(est.)*.
2. **67% of objects get a one-pixel training target:** a weak signal that is
   sensitive to rounding.
3. **Neighbours collide:** for 15% of objects another object of the same
   class sits in the next cell, where the 3×3 peak finding can delete one.
4. **Default limits are too low:** CenterNet keeps 100 detections, and 26.1%
   of test objects lie beyond the 100th in their image.

## 5. What the literature offers

| Method | Kind | AI-TOD-v2 AP | Weights we can run? |
|---|---|---|---|
| [ScaleBridge-Det](https://arxiv.org/abs/2512.01665) | very large (2–3 B parameters) | 35.7 | **TBD** |
| [Dome-DETR-L](https://arxiv.org/abs/2505.05741) | DETR, density-guided queries | 34.6 | yes, ran it |
| YOLOv11-M (in [ScaleBridge-Det's table](https://arxiv.org/abs/2512.01665)) | one-stage, generic | 30.5 | **TBD** |
| [DQ-DETR](https://arxiv.org/abs/2404.03507) | DETR, adaptive number of queries | 30.2 | yes, ran it |
| DetectoRS + [RFLA](https://arxiv.org/abs/2208.08738) / [NWD-RKA](https://arxiv.org/abs/2206.13996) | two-stage + assignment rule | 25.7 / 24.7 | no: link dead / "soon" |
| Faster R-CNN, plain / + RFLA | two-stage (+ assignment rule) | 12.8 / 22.6 | no |
| [TTFNet-GA](https://doi.org/10.1109/tgrs.2024.3430071) | point-based + assignment rule | none on v2 (ours: 25.4–25.7) | yes, ran it |
| CenterNet | point-based | **none published** | — |

Full table with AP_vt and sources:
[centernet-reading-guide.md, section 8](../literature/centernet-reading-guide.md).

**How the methods group.** *Assignment rules* (DotD, NWD-RKA, RFLA, GA) keep
a detector and change only which predictions count as positives during
training; they roughly double a plain detector's AP (Faster R-CNN 12.8 →
22.6). *New detectors* change the network or decoding: point-based (TTFNet,
YOLC, HANet, M-CenterNet) or DETR-style (DQ-DETR, Dome-DETR, which adapt the
number of queries to how crowded an image is). The best numbers come from
DETRs and very large models, but no point-based detector has been trained on
AI-TOD-v2, so whether points are weaker for tiny objects is untested. On v2
test TTFNet-GA with a transformer backbone is level with the CNN one (25.7 vs
25.4) and better on very tiny objects (12.1 vs 10.3 AP_vt), with a quarter of
the parameters.

**What point-based work changed for tiny objects.** CenterNet
([paper](https://arxiv.org/abs/1904.07850)) finds an object as one heatmap
peak at its centre and reads the box size from there; CornerNet
([paper](https://arxiv.org/abs/1808.01244)) uses two corner peaks. Later
work gives tiny objects **more and softer positives** (TTFNet, GA,
M-CenterNet), **a finer grid** (YOLC) or **a closer look at crowded areas**
(YOLC, L-CenterNet, YOLD). None reports on AI-TOD-v2. Details:
[centernet-follow-ups.md](../literature/centernet-follow-ups.md).

## 6. Proposed direction

1. **Train CenterNet DLA-34 on AI-TOD-v2,** from the COCO weights, changing
   only what has to change: 800 px input instead of 512, keep up to 1,500
   detections, train on every object instead of the first 128. This is our
   reference, and a new result in itself.
   - Cost *(est.)*: about 12 GPU-hours on the paper's TITAN V for a 12-epoch
     fine-tune, from CenterNet's 140 COCO epochs in 2.5 days on 8 TITAN V
     ([paper](https://arxiv.org/abs/1904.07850)) scaled to AI-TOD-v2's
     pixel count. The RTX 4090's speed is **TBD**, so a short timing run
     comes first. It costs $0.89 per hour on RunPod.
2. **Change one part at a time** and compare against the reference, cheapest
   first ([gaps G1–G6](../literature/centernet-follow-ups.md#5-gaps-we-could-work-on)):

   | Gap | Problem | Cost |
   |---|---|---|
   | G4 | Peak finding deletes neighbouring objects | decoding only, no training |
   | G1 | Centre → heatmap → centre loses sub-cell accuracy (solved in pose estimation, not for tiny objects) | target and decoder |
   | G2 | Which training-target shape suits tiny objects: no controlled comparison exists | one training run per shape |
   | G3 | Finer output grid (stride 2) vs cost | heavier training |

3. **Bars to reach:** TTFNet-GA (about 25.5 AP) for point-based detectors,
   Dome-DETR-L (34.7) overall.

## 7. Decisions for the team

1. **Starting point:**

   | Option | For | Against |
   |---|---|---|
   | CenterNet DLA-34 trained on AI-TOD-v2 (recommended) | Simple and fast to train; unpublished on AI-TOD-v2; the gaps above are all about its parts | Starts far below the best models |
   | TTFNet-GA | Point-based and already trained for tiny objects (25.4–25.7) | Old code base (MMDetection 2.19, PyTorch 1.10) |
   | Dome-DETR-L | Best model we can run (34.7) | A transformer with density modules: a different research line from objects as points |
   | CornerNet | Two peaks per object | No better than CenterNet zero-shot, and 10× larger than DLA-34 |

2. **Outcome A or B** (survey and benchmark, or survey plus a new method).
   These baselines are enough for A; B needs the training above.
3. **Budget** for training runs.
4. **VisDrone** as a third dataset? The professor suggested it; it has
   published CenterNet and CornerNet results.

## Caveats

- Group A is zero-shot: it measures COCO models on a new domain, not what
  CenterNet can do once trained on AI-TOD-v2.
- AI-TOD-v2 images are cut from VisDrone, DOTA and others, so a model trained
  on those datasets may have seen test scenes. None of the models here was.
- DQ-DETR's own evaluation crashed after the last image (an old numpy call);
  its predictions were complete, and our scorer gave its published 30.5.
- Speeds and FLOPs are not measured yet.
