# CenterNet on tiny objects: what goes wrong, and what we could change

This note explains the candidate problems from section 5 of
[centernet-follow-ups.md](centernet-follow-ups.md) before we pick one: how
AI-TOD-v2 objects differ from COCO objects, what that does to CenterNet, and
what the heatmap encoding and decoding, the training target, the output
stride and the 3×3 max-pool each do, why we would change them, and how we
would test a change. The last part covers running CenterNet on a small device
with ONNX Runtime and quantisation.

Every claim has a source in [section 7](#7-sources). **TBD** means we haven't
checked it, and *(est.)* means we worked it out ourselves. "Measured" means
computed from the AI-TOD-v2 annotation files with
[`scripts/data_stats/centernet_target_geometry.py`](../../scripts/data_stats/centernet_target_geometry.py)
[P1] or the scripts behind [aerial-dataset.md](../datasets/aerial-dataset.md)
[P2]. Object size is the box size √(w·h) in pixels. "Native" means the
original 800×800 AI-TOD-v2 image; "CenterNet default" means the image resized
so its longest side is 512 px, which is what CenterNet's code does in training
and, unless `--keep_res` is given, in testing. The published COCO test results
use `--keep_res` (original size, padded) [P4].

## Short answer

- **A typical AI-TOD-v2 object is about 5× smaller than a typical COCO object**
  (median 11.8 px vs 56 px), there are more of them per image (mean 26.8,
  up to 2,667 vs 7.7 on average) and they often stand in rows, like cars in
  a car park [P2], [P3].
- **On CenterNet's output grid, that means a tiny object covers only 2–3
  cells.** At native size and stride 4 the median object is 3.0 cells across;
  with CenterNet's default resize to 512 px it is 1.9 cells. A COCO object at
  the same settings is about 11 cells across *(est.)* (measured, [P1]).
- **Four things in CenterNet were designed for objects many cells wide, and
  each one breaks differently for tiny objects:**
  - *Encoding and decoding:* the target and the output are tied to whole grid
    cells. A centre 2 px off in x and y costs a COCO-sized box little but
    drops a 12 px box to IoU 0.53 *(est.)*.
  - *Training target:* 67% of objects (94% at CenterNet's default input size)
    get a target of one single pixel, with nothing around it to soften the
    loss (measured).
  - *Output stride:* stride 2 instead of 4 makes most of these problems
    disappear, but the output heads then cost 4× as much (71 instead of 18
    GMACs) *(est.)*.
  - *3×3 max-pool:* 15% of objects (37% at CenterNet's default input size)
    have another object of the same class in the next cell, where the
    max-pool can delete one of the two (measured).
- **Two settings must change before any of that is worth testing:** the input
  size (don't shrink 800 px images to 512) and the object limits (CenterNet
  keeps 100 detections, and trains on the first 128 objects per image; 26% of
  AI-TOD-v2 test objects are out of reach at 100) [P2], [P5].
- **On small devices**, CenterNet is a good fit (no NMS, one output, fully
  convolutional), but quantising it to INT8 may hurt tiny objects more than
  large ones. We found no study that measured this. It is testable on any
  computer; only the speed numbers need the real device.

## 1. CenterNet in one pass

Everything below refers to these steps, so here they are with the parts of
the official code they come from [P4], [P5]:

1. **Input.** In training, the image is resized so its longest side is 512 px
   (with a random 0.6–1.4 rescale). The published test results keep the
   original size, padded to a multiple of 32 (128 for Hourglass).
2. **Network.** A backbone (DLA-34 in the main results) and an upsampling neck
   produce a feature map at **output stride 4**: 1 cell for every 4×4 input
   pixels, so a 512×512 input gives 128×128 cells.
3. **Three heads** on that map, each a 3×3 conv and a 1×1 conv:
   - *heatmap*: one channel per class, a score for "an object centre is in this cell";
   - *size*: width and height of the box;
   - *offset*: where inside the cell the true centre lies (0 to 1 in x and y).
4. **Training targets** for each object (`ctdet.py`):
   - the centre is divided by 4 and rounded down to a whole cell;
   - on that cell, a Gaussian "bump" is drawn on the object's class channel.
     Its radius comes from the box size: the largest shift that would still
     leave a box with IoU ≥ 0.7 against the true one;
   - the size and offset targets are set on that one cell only.
5. **Loss.** A focal loss on the heatmap: the centre cell is the only
   positive; every other cell is a negative, but its penalty is scaled down by
   (1 − Gaussian value)⁴, so cells near the centre are punished less. L1 loss
   on size (weight 0.1) and offset (weight 1), at the centre cell only.
6. **Decoding.** A 3×3 max-pool keeps only cells that are at least as high as
   their 8 neighbours, the 100 highest are kept, and each becomes a box:
   (cell + offset) × 4 ± size / 2. There is no NMS.

## 2. How AI-TOD-v2 objects differ from COCO

| | COCO 2017 | AI-TOD-v2 | Source |
|---|---|---|---|
| Median object size | 56 px | 11.8 px (p10 7.7, p90 17.3) | [P3], [P2] |
| Under 16 px / under 32 px | 12.6% / 31.5% | 85.9% / 98.2% | [P3], [P2] |
| Under 8 px | 3.0% | 12.4% | [P3], [P2] |
| Objects per image | 7.7 on average | mean 26.8, median 4, max 2,667 | [P3], [P2] |
| Images with more than 100 objects | **TBD** | 6.7% of test images; 26.1% of test objects lie beyond the 100th in their image | [P6] |
| Classes | 80, everyday scenes | 8, seen from above; 88% vehicles | [P3], [P2] |
| Image size | longest side 640 px | 800×800 | [P3], [P2] |
| Median object at stride 4, CenterNet default input | ≈ 11 cells *(est.)* | 1.9 cells (3.0 at native size) | [P1] |
| One-pixel heatmap target (radius 0), stride 4 | **TBD** (needs the COCO annotation file) | 67% native, 94% at CenterNet default | [P1] |

Besides size, three differences matter:

- **Little to see.** A 10×10 px car is 100 pixels. It has an outline and a
  colour but almost no texture, and from above many cars look alike. The
  network has to tell it apart from background clutter using very few
  pixels, and its features come mostly from the surroundings *(est.)*.
- **Crowds of the same class.** Cars in a car park or ships in a harbour stand
  in rows, a few pixels apart. In 15% of objects, another object of the same
  class has its centre in the next grid cell (native, stride 4, measured).
- **Uneven numbers.** The median image has 4 objects, but some have
  thousands, so a fixed limit on detections per image matters far more than
  on COCO.

### Why this hurts CenterNet in particular

CenterNet's design rests on one assumption: **an object is much larger than a
grid cell**. On COCO, at 11 cells across, an object's centre is a clear peak
in the middle of a large region; rounding the centre to a cell costs a few
percent of the object's width; neighbouring objects of the same class are
rarely in adjacent cells; and 100 detections per image is plenty. On
AI-TOD-v2, every one of these stops being true. The four parts in section 3
are the four places where the assumption is built in.

Two problems are about settings, not design, and we fix them in the baseline
rather than study them:

- **Resizing to 512 px shrinks AI-TOD-v2 objects by 36%** (800 → 512).
  One-pixel targets rise from 67% to 94% (measured). We train and test at
  800 px or larger (CenterNet's `--keep_res` option keeps the original size
  [P4]).
- **Object limits.** CenterNet keeps the 100 best detections and trains on at
  most 128 objects per image [P5]. On AI-TOD-v2 that puts 26.1% of test
  objects out of reach and drops 20.1% of trainval objects from training. We
  already decided to raise the detection limit to at least 1,500 [P6].

## 3. The four parts, one by one

### 3.1 Heatmap encoding and decoding

**What it is.** *Encoding* turns a box into the training target: the true
centre (e.g. 37.6, 52.3 in grid units) becomes "a peak at cell (37, 52)" plus
an offset target (0.6, 0.3). *Decoding* turns the network's output back into a
box: find the peak cell, add the predicted offset, multiply by the stride.

**Why it's built this way.** A grid of cells is what a convolutional network
outputs naturally, and a peak per object is easy to learn with a
classification loss. The offset head was CenterNet's way of recovering the
detail lost by rounding [P5].

**Why it may fail for tiny objects.**

- *The error budget is tiny.* With the box size correct, a centre that is off
  by d px in both x and y gives these IoUs *(est.)* [P1]:

  | Box side | d = 0.5 px | 1 px | 2 px | 4 px (one stride-4 cell) |
  |---|---|---|---|---|
  | 8 px | 0.78 | 0.62 | 0.39 | 0.14 |
  | 12 px | 0.85 | 0.72 | 0.53 | 0.29 |
  | 56 px (COCO median) | 0.97 | 0.93 | 0.87 | 0.76 |

  AP is averaged over IoU thresholds from 0.5 to 0.95, so for an 8–12 px box
  a 1–2 px error already loses most of the score. The whole localisation
  then rests on the offset head being nearly perfect.
- *The target is biased.* The peak is drawn on the rounded cell, not at the
  true position. A centre at 37.9 and one at 37.1 get the same heatmap
  target. Pose estimation found that this rounding alone costs accuracy, and
  more so on low-resolution heatmaps [C13].
- *Off-centre peaks have no box.* Size and offset are trained only at the
  centre cell. If the predicted peak lands one cell away, which is easy when
  the object is 2–3 cells wide, the size and offset read there were never
  trained for this object *(est.: our reading of the code [P4])*.

**What others did.** CenterNet's answer is the offset head. In pose
estimation, DARK draws the target Gaussian at the exact sub-pixel position
and decodes the peak by fitting its shape around the maximum (a Taylor
expansion) instead of taking the top cell [C13]. SimCC drops the 2-D heatmap
and classifies x and y separately into bins finer than a pixel [C14]. We found
no paper that tries these in CenterNet for tiny objects (see
[centernet-follow-ups.md](centernet-follow-ups.md#32-output-resolution-and-peak-decoding)).

**What we could try.**

1. *Unbiased encoding:* draw the Gaussian centred at the true sub-cell
   position, so the heatmap itself carries where in the cell the centre is.
2. *Sub-pixel decoding:* refine each peak from its 3×3 neighbourhood
   (DARK-style fit or a weighted average) and compare with, or combine with,
   the offset head.
3. *Classify the offset:* split each cell into k×k sub-positions and predict
   which one holds the centre, instead of regressing a number. This is the
   SimCC idea adapted to a detector: SimCC predicts one x and one y per
   person crop, which doesn't work for hundreds of objects in one image, but
   it does work per cell *(est.)*.

**How we would test it.**

- *Oracle test, no training needed:* turn the ground-truth boxes into targets
  and decode them back, as if the network were perfect, and score the result.
  With and without the offset, this shows how much AP the grid alone can
  cost on AI-TOD-v2. If the loss is small, this direction is not worth it.
- *Decoding only:* apply new decoders to a trained baseline. No retraining,
  so very cheap (step 3 of our plan in CLAUDE.md).
- *Encoding:* retrain with the new target. Measure AP, **AP75** (strict
  localisation), AP_vt and AP_t, and the mean centre error of matched
  detections in pixels.

### 3.2 The training target: which shape suits tiny objects

**What it is.** The target decides which cells the network should fire on and
how hard it is punished for firing near, but not on, the centre. CenterNet
has one positive cell per object and a Gaussian around it that softens the
penalty on its neighbours.

**Why it's built this way.** One positive per object means one detection per
object, which is what lets CenterNet skip NMS. The Gaussian accepts that a
peak one or two cells off is still a good box for a large object: the radius
is chosen so that a box moved by that radius still has IoU ≥ 0.7 [P5].

**Why it may fail for tiny objects.**

- *No soft region at all.* At stride 4, a square box needs to be at least
  12.1 px wide to get a radius of 1, and 28.1 px for a radius of 2 (measured
  from CenterNet's own radius formula [P1]). The AI-TOD-v2 median is 11.8 px,
  so 67% of objects get radius 0: the target is a single 1 with zeros all
  around. A zero means full penalty, so a prediction one cell off is
  punished as hard as a prediction on empty background.
- *The formula is right, but harsh.* For a 12 px box, moving by one cell
  (4 px) really does drop IoU below 0.3 (table above), so radius 0 follows
  logically. But for learning, a single "correct" pixel next to fully-punished
  neighbours is a hard and noisy signal, especially when the true centre is
  close to the border between two cells.
- *Very few positives.* At 800×800 and stride 4 there are 200 × 200 × 8 =
  320,000 heatmap values per image and, in the median image, 4 positives
  *(est.)*. The focal loss was made for this imbalance, but tiny objects
  make it extreme.

**What others did.** TTFNet uses an elliptical Gaussian shaped like the box
[C11]. L-CenterNet and YOLD replace the Gaussian with distance-transform maps
[C6], [C7]. Gaussian assignment (GA) models boxes as 2-D Gaussians to give
tiny objects more positive samples [C16]. CenterNet Update uses several
positive cells per object [C10]. Our CLAUDE.md lists more options: a larger
fixed radius, "anywhere inside the box", and receptive-field-based assignment
(RFLA). Each paper tested its own target with its own backbone and tricks;
nobody compared them side by side.

**What we could try.** On one fixed setup (same backbone, schedule and
input size), swap only the target:

1. the original Gaussian (baseline);
2. a minimum radius of 1 (the simplest fix);
3. a box-shaped elliptical Gaussian (TTFNet);
4. a distance-transform map (L-CenterNet / YOLD);
5. several positive cells per object (CenterNet Update);
6. Gaussian assignment (GA).

**How we would test it.** One training run per target, on a subset or a short
schedule if our GPU requires it. Measure AP_vt, AP_t, AP_s, recall at 1,500
detections and the number of duplicate detections per object. Targets with
several positives may need NMS again, which changes the speed; we measure it.

### 3.3 Output stride

**What it is.** How much smaller the output grid is than the input. CenterNet
uses 4. It is the single number behind most of the problems above.

**Why it's built this way.** Stride 4 is a trade-off. Finer grids make the
heads and the last upsampling layers much more expensive, because their cost
grows with the number of cells, i.e. with 1/stride². On COCO, objects are
large enough that stride 4 loses little.

**Why it matters for tiny objects** (AI-TOD-v2 test, native 800×800; heads
only, DLA-34 head sizes, 8 classes) [P1]:

| Stride | Output grid | Median object | One-pixel target | Same-class neighbour in 3×3 | Head cost | 64-channel map (fp32, per image) |
|---|---|---|---|---|---|---|
| 4 | 200×200 | 3.0 cells | 67.2% | 14.8% | 17.8 GMACs *(est.)* | 10 MB *(est.)* |
| 2 | 400×400 | 5.9 cells | 6.8% | 0.8% | 71.3 GMACs *(est.)* | 39 MB *(est.)* |
| 1 | 800×800 | 11.8 cells | 0.5% | 0.2% | 285.1 GMACs *(est.)* | 156 MB *(est.)* |

Going from stride 4 to 2 nearly removes the one-pixel targets and the
neighbour collisions, which is why YOLC went all the way to full resolution
[C5]. But the heads alone cost 4× more, and training memory grows too. For
comparison, the whole DLA-34 classifier is 3.1 GMACs at 224×224 [P7]; the
cost of the full detector at 800×800 is **TBD**.

Note that enlarging the input image 2× at stride 4 gives the same grid as
stride 2, but runs the whole backbone on 4× the pixels. Changing the stride
only changes the neck and the heads, so it is the cheaper of the two.

**What others did.** HigherHRNet adds a stride-2 heatmap with a transposed
convolution, which helps small persons most [C12]. YOLC uses a stride-1
heatmap, but didn't measure how much of its gain comes from that [C5].

**What we could try.** Stride 4 vs 2 (and 1 on crops), with AP, AP_vt and
AP_t next to GMACs, latency and memory. The most interesting question
combines this with 3.1: **can a better encoding at stride 4 recover what
stride 2 gives, at a quarter of the head cost?** That matters directly for
small devices.

### 3.4 Peak finding with a 3×3 max-pool

**What it is.** At inference, CenterNet keeps a heatmap cell only if no
neighbour in its 3×3 window is higher, on the same class channel. This
replaces NMS: it is one cheap GPU operation and needs no box overlaps [P5].

**Why it's built this way.** With one peak per object and objects many cells
apart, a local maximum is an object. On COCO two same-class centres in
adjacent cells are rare.

**Why it may fail for tiny objects.**

- *Adjacent objects merge.* If two cars have their centres in neighbouring
  cells, only the higher peak survives (unless both are exactly equal). On
  AI-TOD-v2 test, 14.8% of objects have a same-class centre in their 3×3
  window at native size and stride 4, and 36.7% at CenterNet's default 512
  px input (measured [P1]). That's the number at risk; how many are actually
  lost depends on the predicted heatmap.
- *Same cell, one box.* Two objects whose centres fall in the same cell can
  never both be detected: one cell gives one box. That's 0.4% of objects at
  native size and 2.6% at 512 px (measured).
- *The opposite problem.* One object can also produce two peaks two cells
  apart, which the 3×3 window doesn't merge; YOLC smooths the heatmap before
  finding peaks to suppress such duplicates [C5].

**What we could try.** Stride 2 (14.8% → 0.8%); finding peaks on a finer,
upsampled heatmap; a window sized to the object or to the local density; or
letting each cell predict more than one object. Each is a change to decoding
only, except the last.

**How we would test it.** First the oracle test: decode the ground-truth
heatmap with the 3×3 max-pool and count how many objects disappear. Then, on
a trained model, compare recall for objects with and without a close
same-class neighbour. Cheap, and no retraining needed for most variants.

### How the four relate

They are not independent. The stride sets how many cells an object covers;
that decides how often the target collapses to one pixel (3.2), how much
rounding matters (3.1) and how often neighbours share a window (3.4). So the
stride is the "brute force" answer to all three, and 3.1, 3.2 and 3.4 are
cheaper, targeted answers. A study that compares the targeted fixes against
simply lowering the stride, on both accuracy and cost, covers all four.

## 4. Small devices: ONNX Runtime and quantisation

**Why CenterNet suits small devices.** It is fully convolutional, has one
output resolution and no NMS. The max-pool and top-k decoding are standard
operations, so the whole detector, decoding included, can in principle be
exported as one graph *(est.)*.

**What the toolchain offers.** ONNX Runtime has two kinds of post-training
INT8 quantisation [P8]:

- *static:* the value ranges of activations are measured once on calibration
  images; recommended for CNNs;
- *dynamic:* ranges computed on the fly at each run; more accurate, but
  slower, recommended for RNNs and transformers.

If neither is accurate enough, the model can be retrained with
quantisation-aware training (QAT) in PyTorch and exported again; ONNX Runtime
doesn't do QAT itself [P8]. Single nodes can be left unquantised
(`nodes_to_exclude`) [P9].

**What could go wrong for tiny objects** (our hypotheses, to be measured):

- *Weak peaks.* If tiny objects get lower heatmap scores than large ones,
  INT8 rounding may push some peaks down into the background, or flatten two
  neighbouring cells to the same value, so the 3×3 max-pool keeps both (a
  duplicate) *(est.)*.
- *Size precision.* An INT8 output has 256 steps across its calibrated range.
  If that range is set by the few large objects, one step may be close to a
  pixel, which is a lot for an 8 px box *(est.)*.
- *Deformable convolutions.* The official DLA-34 model uses deformable
  convolutions in its upsampling [P4]. ONNX has a `DeformConv` operator, and
  ONNX Runtime's current CPU and CUDA backends list it for float types only
  [P10], [P11], so these layers would stay in float, and other runtimes
  (mobile, NPUs) may not support them at all (**TBD**). A version with plain
  convolutions may be needed.
- *The stride-4 head is the expensive part:* 17.8 GMACs for the heads alone
  at 800×800 *(est.)*. A lighter head (64 channels instead of 256, as
  CenterNet uses for ResNets [P4]) cuts that by about 4× *(est.)*.

**What we could do.**

1. Export a trained CenterNet to ONNX; check the outputs match PyTorch.
2. Quantise: static INT8, per layer and per channel, with and without the
   heads in float; then QAT if needed.
3. Compare **how much AP each size bin loses**: AP_vt and AP_t on AI-TOD-v2
   against AP_M and AP_L on COCO. Our hypothesis is that tiny objects lose
   more; we found no paper that measured this (see
   [centernet-follow-ups.md](centernet-follow-ups.md#34-efficiency-and-small-devices)).
4. Measure latency, peak memory and model size on CPU (our own computers),
   then on a real small device if we get one. Accuracy can be measured on
   any machine; only speed needs the device.
5. Combine with 3.3: stride 2 with INT8 vs stride 4 with float, at the same
   latency.

## 5. First steps on AI-TOD-v2, in order

1. **Baseline:** CenterNet (DLA-34) on AI-TOD-v2 at 800 px or larger, with
   1,500+ detections per image and no 128-object limit in training. This is
   the first CenterNet result on AI-TOD-v2.
2. **Oracle tests (no training):** how much AP the grid rounding (3.1) and the
   3×3 max-pool (3.4) cost with a perfect network, at strides 4, 2 and 1.
   These tell us which problem is the largest before we spend GPU time.
3. **Decoding-only changes** on the trained baseline (3.1, 3.4).
4. **Retraining:** training targets (3.2) and stride (3.3).
5. **Deployment:** export the best model to ONNX and quantise it (section 4).

Steps 2 and 3 cost almost nothing and can decide between the directions.

## 6. Open items

- [ ] Measure the COCO figures marked **TBD** in section 2 (needs the 241 MB
      COCO annotation file; run `centernet_target_geometry.py` on val 2017).
- [ ] Write the oracle test (encode the ground truth, decode it, score it).
- [ ] Measure full-detector GMACs and memory of DLA-34 CenterNet at 800×800.
- [ ] Check which small-device runtimes support deformable convolutions.

## 7. Sources

- [P1] Our measurement: [`scripts/data_stats/centernet_target_geometry.py`](../../scripts/data_stats/centernet_target_geometry.py) on the AI-TOD-v2 trainval and test annotation files (files and their provenance are kept outside the repo, see [aerial-dataset.md](../datasets/aerial-dataset.md)). Trainval and test agree to within 1 point; test values are quoted. Its native stride-4 figures match the 67.2% radius-0 and 0.4% same-cell shares of `aerial_size_stats.py`
- [P2] [aerial-dataset.md](../datasets/aerial-dataset.md), section 2.1, measured with `scripts/data_stats/aerial_size_stats.py` and `scripts/data_stats/detection_cap_stats.py`
- [P3] [reference-benchmark.md](../datasets/reference-benchmark.md), section on MS COCO 2017
- [P4] CenterNet official code: target generation and input resizing (`src/lib/datasets/sample/ctdet.py`), Gaussian radius (`src/lib/utils/image.py`), decoding (`src/lib/models/decode.py`), defaults (`src/lib/opts.py`), DLA-34 with deformable convolutions (`src/lib/models/networks/pose_dla_dcn.py`) — <https://github.com/xingyizhou/CenterNet/tree/master/src/lib>
- [P5] Zhou et al., *Objects as Points* — <https://arxiv.org/abs/1904.07850>; object and detection limits in [centernet-backbones-and-anchor-free.md](../models/centernet-backbones-and-anchor-free.md) [M5]
- [P6] Decision to keep at least 1,500 detections per image: [centernet-backbones-and-anchor-free.md](../models/centernet-backbones-and-anchor-free.md), section 6
- [P7] DLA-34 ImageNet classifier, 3.1 GMACs at 224×224: [models/centernet-dla34/about.md](../../models/centernet-dla34/about.md) (timm model card)
- [P8] ONNX Runtime, *Quantize ONNX models* — <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>
- [P9] ONNX Runtime quantisation code, `nodes_to_exclude` option — <https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/quantize.py>
- [P10] ONNX operators, `DeformConv` (opset 19 and 22) — <https://github.com/onnx/onnx/blob/main/docs/Operators.md#DeformConv>
- [P11] ONNX Runtime operator kernels (main branch, read 19 December 2026): `DeformConv` on CPU (float, double) and CUDA (float types), opset 22+ — <https://github.com/microsoft/onnxruntime/blob/main/docs/OperatorKernels.md>
- [C5]–[C16]: as listed in [centernet-follow-ups.md](centernet-follow-ups.md#7-sources)
