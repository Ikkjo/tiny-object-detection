# Reading "Objects as Points" again: the parts others changed

A guide for re-reading the CenterNet paper [R1] with one question in mind:
**which of its design choices did later detectors change, how, and why?**
It goes through the method part by part. For each part:

- **Read:** where it is in the paper (section, equation, table);
- **What it says:** the choice the paper makes;
- **Why:** the paper's reason, where it gives one;
- **What tiny objects do to it:** with our AI-TOD-v2 measurements;
- **Who changed it:** each later detector's change, side by side;
- **Questions to think about.**

Section numbers follow the arXiv version [R1]. Every claim has a source in
[section 9](#9-sources); **TBD** means we haven't checked it, *(est.)* means
our own reasoning or calculation. AI-TOD-v2 figures marked "measured" come
from [`centernet_target_geometry.py`](../../scripts/data_stats/centernet_target_geometry.py)
(details in [centernet-tiny-object-problems.md](centernet-tiny-object-problems.md)).

## Which parts were changed most

| Part of CenterNet | Paper | Changed by | How often, among tiny-object work |
|---|---|---|---|
| 1. Heatmap target (the Gaussian) | Sec. 3 | TTFNet, CenterNet Update, M-CenterNet, GA, L-CenterNet, YOLD, Mask focal loss, OCDet | **Most often** |
| 2. Focal loss on the heatmap | Sec. 3, Eq. 1 | GA (weights positives by size), Mask focal loss | Sometimes, usually together with part 1 |
| 3. Offset (sub-cell position) | Sec. 3, Eq. 2 | Pose estimation (DARK, SimCC, HigherHRNet); YOLC indirectly | Rarely in detection |
| 4. Size regression and its loss | Sec. 4, Eq. 3–4 | TTFNet, CenterNet Update, YOLC, L-CenterNet, YOLD | **Very often** |
| 5. From points to boxes (3×3 peaks, top 100) | Sec. 4, Sec. 6.1.1 | YOLC, SDANet, CenterNet2 | Sometimes |
| 6. Output stride, backbone and neck | Sec. 3, Sec. 5 | YOLC, HANet, CenterNet Update, Swin-neck CenterNet | Often |
| 7. Image size and where to look | Sec. 5, Table 3a | YOLC, L-CenterNet, YOLD, coarse-to-fine | Often, in aerial work |

Sources for the "changed by" column are in
[centernet-follow-ups.md](centernet-follow-ups.md) and in each part below.

---

## 1. The heatmap target

**Read:** Sec. 3 ("Preliminary"), the paragraph that starts "For each ground
truth keypoint", up to Eq. 1.

**What it says.** Each object's centre p is divided by the stride R and
rounded down, p̃ = ⌊p/R⌋. On that cell a Gaussian is drawn,
Y = exp(−((x−p̃x)² + (y−p̃y)²) / 2σp²), with "an object size-adaptive standard
deviation" σp taken from CornerNet. Where two Gaussians of the same class
overlap, the maximum is kept [R1].

**Why.** The Gaussian isn't the target itself; the target is the single
centre cell. The Gaussian tells the loss (part 2) how much to *forgive*
predictions near the centre. The size of the forgiving region comes from
CornerNet's rule: shifting the box within the radius still leaves a box with
high IoU against the true one. CenterNet's code uses IoU ≥ 0.7 [R2].

**What tiny objects do to it.** At stride 4, a box needs to be at least
12.1 px wide to get a radius of 1. 67% of AI-TOD-v2 objects get radius 0: one
cell with value 1 and nothing around it (measured). The forgiving region
disappears exactly for the objects that need it most.

**Who changed it:**

| Detector | Change | Tested on |
|---|---|---|
| TTFNet [R3] | Elliptical Gaussian that follows the box's shape instead of a circle | COCO |
| CenterNet Update [R4] | More positive cells per object (a 3×3 centre region) | COCO |
| M-CenterNet [R5] | Several centre points per tiny object (details **TBD**: paper paywalled) | AI-TOD v1 |
| GA, Gaussian assignment [R6] | Boxes as 2-D Gaussians; positives by a threshold on that Gaussian, so tiny objects get more of them; also used on TTFNet | AI-TOD and three other tiny-object datasets |
| L-CenterNet [R7], YOLD [R8] | No Gaussian: a distance-transform map (inverse-square distance to the point) | VisDrone, UAVDT |
| Mask focal loss [R9] | Changes σ so small objects get a stronger response | Crowd counting |
| OCDet [R10] | Target derived from the box ("generalized centerness") | Centre detection on NPUs |

**What differs between them.** Two separate ideas are mixed here:
- *more positives* (CenterNet Update, GA, M-CenterNet): more cells count as
  "this is the object";
- *a different shape of forgiveness* (TTFNet, distance maps, Mask focal
  loss): still one positive, but the region around it is softened
  differently.

RFLA [R11] belongs to the first idea, but chooses positives by comparing the
**receptive field** of each cell (modelled as a Gaussian) with the object's
Gaussian, instead of using the box alone. Nobody has applied it to
CenterNet's heatmap (see [centernet-follow-ups.md](centernet-follow-ups.md#5-gaps-we-could-work-on)).

**Questions to think about.**
- With radius 0, is the problem the *number* of positives, or the *missing
  forgiveness* around the one positive?
- More positives mean more peaks per object. What does that do to the
  NMS-free decoding in part 5?
- Should the target depend on the object's size, on the cell's receptive
  field, or on both?

## 2. The focal loss on the heatmap

**Read:** Sec. 3, Eq. 1 and the two sentences after it.

**What it says.** At the centre cell: (1 − Ŷ)^α log Ŷ. Everywhere else:
(1 − Y)^β Ŷ^α log(1 − Ŷ). α = 2, β = 4, as in CornerNet. The sum is divided
by N, the number of objects in the image, "to normalize all positive focal
loss instances to 1" [R1].

**Why.** Almost every cell is background, so a plain loss would be dominated
by easy negatives. The Ŷ^α factor (from focal loss) turns down easy cells;
the (1 − Y)^β factor turns down cells near a centre, using the Gaussian from
part 1.

**What tiny objects do to it.**
- With radius 0, Y = 0 on every neighbour, so (1 − Y)^β = 1: the β term does
  nothing (part 1).
- N is small in a typical AI-TOD-v2 image (median 4 objects) and huge in
  others (up to 2,667) [R12]. Dividing by N gives one object in a sparse
  image far more weight than one in a dense image *(est.)*.
- At 800×800 there are 320,000 heatmap values (8 classes) for a median of 4
  positives *(est.)*.

**Who changed it.** GA adjusts the weight of positives so objects of
different sizes contribute in balance [R6]. Mask focal loss reworks the
loss around the Gaussian [R9]. Most detectors keep Eq. 1 and change the
target in part 1 instead.

**Questions to think about.**
- Is α = 2, β = 4, tuned on COCO, still right when most objects have
  radius 0?
- Should the normalisation be per image (N) or per batch?

## 3. The offset: recovering what rounding lost

**Read:** Sec. 3, Eq. 2 and the sentence before it ("To recover the
discretization error caused by the output stride").

**What it says.** A separate head predicts p/R − p̃, the fraction of a cell
lost by rounding down. L1 loss, only at the centre cell, shared by all
classes [R1].

**Why.** At stride 4, rounding moves the centre by up to 4 px. For COCO
objects that's a small fraction of the box.

**What tiny objects do to it.** For a 12 px box, a centre 2 px off in x and
y drops IoU to 0.53; 4 px drops it to 0.29 *(est.)*. The whole localisation
rests on the offset head, and it is trained at one cell per object.

**Who changed it.** In detection, almost nobody. YOLC raises the heatmap to
full resolution, which makes the offset almost unnecessary [R13]. Pose
estimation, which uses the same heatmap-plus-offset idea, changed it a lot:
DARK centres the target Gaussian at the exact sub-pixel position and reads
the peak's shape, SimCC classifies x and y into sub-pixel bins, HigherHRNet
adds a stride-2 heatmap [R14], [R15], [R16].

**Questions to think about.**
- How much AP do we lose to rounding alone? (An oracle test can tell,
  without training; see [centernet-tiny-object-problems.md](centernet-tiny-object-problems.md#31-heatmap-encoding-and-decoding).)
- Is it better to fix the offset, or to make the grid finer (part 6)?

## 4. Size regression and its loss

**Read:** Sec. 4, Eq. 3 and Eq. 4, the sentence "We do not normalize the
scale and directly use the raw pixel coordinates", and Sec. 6.1.1 with
Table 3b–c (λ_size and L1 vs smooth L1).

**What it says.** One head predicts width and height in raw pixels (of the
output grid), L1 loss at the centre cell only, weighted by λ_size = 0.1.
Total loss L = L_k + 0.1·L_size + 1·L_off. L1 beat smooth L1 by 2.4 AP, and
λ_size = 0.1 beat 0.2 and 0.02 [R1].

**Why.** Simplicity: no anchors, no normalisation. λ_size is small because
sizes range from 0 to the output size, not 0 to 1.

**What tiny objects do to it** *(est.)*.
- L1 on raw pixels treats a 2 px error the same on a 10 px box and a 200 px
  box. For the large box that's nothing; for the tiny box it destroys the
  IoU. The loss doesn't know which error matters.
- The error is measured on width and height separately, not on how well the
  box overlaps.
- Only one cell per object trains the size head.

**Who changed it:** this is the part tiny-object CenterNets change most.

| Detector | Size loss | Where trained |
|---|---|---|
| CenterNet | L1 on raw width and height | centre cell only |
| TTFNet [R3] | GIoU on the box; distances to the four edges | many cells in a Gaussian area, weighted |
| CenterNet Update [R4] | GIoU | more positive cells |
| YOLC [R13] | Gaussian Wasserstein distance (boxes as Gaussians) | **TBD** |
| L-CenterNet [R7] | NWD (normalised Wasserstein distance) | **TBD** |
| YOLD [R8] | Loss weighted by object area | **TBD** |

**What differs between them.** All replace "error in pixels" with "error in
overlap", and the tiny-object ones use a Gaussian distance instead of IoU,
because IoU falls to 0 as soon as two tiny boxes stop overlapping (the NWD
argument, [R12]).

**Questions to think about.**
- Is the problem the loss's *form* (L1 vs overlap) or that only one cell is
  trained?
- Does a Gaussian distance help localisation (AP75) or only recall?

## 5. From points to boxes: peaks, top 100, no NMS

**Read:** Sec. 4, the paragraph "From points to bounding boxes"; Sec. 6.1.1,
"Center point collision" and "NMS".

**What it says.** For each class, keep every cell that is at least as high as
its 8 neighbours (a 3×3 max-pool), take the top 100, and turn each into a box
with its offset and size. No NMS. On COCO, only 614 pairs out of 860,001
objects share a centre cell at stride 4; adding NMS changed AP by +0.5
(DLA-34) and 0 (Hourglass) [R1].

**Why.** One peak per object makes NMS unnecessary, which is simpler and
faster, and runs on a device as one max-pool.

**What tiny objects do to it.** On AI-TOD-v2 test (measured, native size,
stride 4):
- 0.4% of objects share a centre cell with another object of the same class
  (COCO, from the paper's 614 pairs: about 0.14% of objects *(est.)*, and the
  paper's count may include pairs of different classes);
- 14.8% have a same-class neighbour inside the 3×3 window, where the
  max-pool can delete one of the two;
- the top 100 leaves 26.1% of objects out of reach [R12].

**Who changed it.** YOLC smooths the heatmap with a Gaussian filter before
finding peaks, to remove duplicate peaks [R13]. SDANet finds dense clusters
and matches centres inside them, for crowded small vehicles [R17].
CenterNet2 puts CenterNet in a two-stage detector and brings NMS back [R4].

**Questions to think about.**
- The COCO collision argument (614 pairs) was the paper's evidence that one
  peak per object is safe. Does it still hold at 15% neighbours?
- Is a fixed 3×3 window right when objects are 2–3 cells wide and packed?

## 6. Output stride, backbone and neck

**Read:** Sec. 3 first paragraph ("We use the default output stride of R = 4
in literature"); Sec. 5 "Implementation details" (Hourglass, ResNet with
up-convolutions and deformable conv, DLA with deformable conv).

**What it says.** All backbones end at stride 4: 512×512 → 128×128. Each head
is a 3×3 conv (256 channels) and a 1×1 conv. ResNet and DLA get deformable
convolutions in the upsampling layers [R1].

**Why.** Stride 4 is "the default in literature", taken from pose estimation;
the paper gives no other reason.

**What tiny objects do to it.** The median AI-TOD-v2 object is 3 cells wide
at stride 4 and 6 at stride 2. At stride 2, one-pixel targets fall from 67%
to 7% and 3×3 neighbours from 15% to 0.8%, but the heads cost 4× more
(measured; cost *(est.)*).

**Who changed it.** YOLC: stride 1 with HRNet [R13]. HANet: multi-scale
keypoint detector with scale-specific features [R18]. CenterNet Update:
several FPN levels [R4]. Swin-neck CenterNet: a transformer backbone and
neck, smaller windows better for small birds [R19].

**Questions to think about.**
- Stride 4 came from pose estimation, not from detection. What would a
  detector designed for 12 px objects choose?
- Is a finer grid worth its cost, or can parts 1, 3 and 5 recover most of
  the gain at stride 4?

## 7. Image size and where to look

**Read:** Sec. 5 "Training" (512×512 input, random scaling 0.6–1.3,
cropping); Sec. 6.1.1 "Training and Testing resolution" with Table 3a.

**What it says.** Train on 512×512 crops; test at the original image size,
padded. Original size: 36.3 AP; 512: 36.2; 384: 33.2 [R1].

**Why.** Speed: lower resolutions run faster at some cost in AP.

**What tiny objects do to it.** Resizing an 800 px AI-TOD-v2 image to 512
shrinks objects by 36% and raises one-pixel targets from 67% to 94%
(measured). On large images (aerial scenes, SODA-D), the whole image doesn't
fit at a size where tiny objects survive.

**Who changed it.** YOLC, L-CenterNet and YOLD use the heatmap as a density
map and re-detect dense regions in zoomed-in crops; each crop adds time
(YOLC: 0.18 s per image without crops, 0.72 s with three) [R13], [R7], [R8].

**Questions to think about.**
- Is it cheaper to zoom into some regions or to run the whole image at a
  finer stride?

## 8. Where the field stands on AI-TOD-v2

Published results, trained on AI-TOD-v2 trainval, test set, AP. Sources in
[centernet-backbones-and-anchor-free.md](../models/centernet-backbones-and-anchor-free.md)
and [aerial-papers.md](aerial-papers.md); the RFLA rows and DQ-DETR's README
number from [mmdet-rfla](https://github.com/Chasel-Tsui/mmdet-rfla) and
[DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR).

| Kind | Method | AP | AP_vt |
|---|---|---|---|
| Two-stage, plain | Faster R-CNN R-50 | 12.8 | 0.0 |
| Anchor-free, plain | FCOS R-50 | 13.4 | 2.5 |
| Assignment rule on FCOS | FCOS + RFLA | 15.6 | **TBD** |
| Assignment rule on Faster R-CNN | + NWD-RKA / + RFLA | 21.4 / 22.6 | 7.7 / 8.6 |
| Assignment rule on DetectoRS | DetectoRS + NWD-RKA / + RFLA | 24.7 / 25.7 | **TBD** / 9.2 |
| DETR-style | DINO (re-implemented by DQ-DETR) | 25.9 | 12.7 |
| DETR-style, tiny-object | DQ-DETR | 30.2 (paper); 30.5 (its README) | 15.2 (README) |
| DETR-style, tiny-object | Dome-DETR-L ([paper](https://arxiv.org/abs/2505.05741), Table 1; [README](https://github.com/RicePasteM/Dome-DETR)) | 34.6 (paper); 34.7 (README) | 19.0 (paper) |
| One-stage, recent | YOLOv11-M (in ScaleBridge-Det's table) | 30.5 | **TBD** |
| Very large model | ScaleBridge-Det (2–3 B parameters) | 35.7 | **TBD** |
| Point-based (CenterNet family) | none published on AI-TOD-v2 | — | — |

On AI-TOD **v1** (other labels, not comparable with the table above):
M-CenterNet 14.5 AP; HANet 22.1; TTFNet-GA 21.8 and TTFNet-MiTB1-GA 24.2,
against 24.8 for the best multi-stage detector in GA's comparison [R5], [R18],
[R6]. The GA models were trained on v1 train and their numbers are on v1
**val** (training logs shipped with the weights; see
[baseline-runs-design.md](../specs/baseline-runs-design.md#group-b-trained-on-ai-tod)).

What this shows:
- Assignment rules roughly double a plain detector's AP on AI-TOD-v2
  (Faster R-CNN 12.8 → 22.6 with RFLA).
- The best results come from DETR-style detectors and very large models,
  not from point-based ones.
- The closest point-based results (TTFNet-GA, HANet) are near the
  assignment-rule detectors, but on v1.

## 9. Sources

- [R1] Zhou et al., *Objects as Points* — <https://arxiv.org/abs/1904.07850>
- [R2] CenterNet code, `src/lib/utils/image.py` (`gaussian_radius`, `min_overlap=0.7`) — <https://github.com/xingyizhou/CenterNet/blob/master/src/lib/utils/image.py>
- [R3] Liu et al., *TTFNet* — <https://arxiv.org/abs/1909.00700>; summary in [paper-log.md](paper-log.md) (L60)
- [R4] Zhou et al., *Probabilistic two-stage detection* (CenterNet2, CenterNet Update) — <https://arxiv.org/abs/2103.07461>
- [R5] Wang et al., *Tiny Object Detection in Aerial Images* (M-CenterNet) — <https://doi.org/10.1109/icpr48806.2021.9413340>
- [R6] Zhang et al., *Label Assignment Matters: A Gaussian Assignment Strategy for Tiny Object Detection*, TGRS 2024 — <https://doi.org/10.1109/tgrs.2024.3430071>; code and model table <https://github.com/zf020114/GaussianAssignment>
- [R7] Shang, Gao, Dong, *L-CenterNet*, IGARSS 2025 — <https://doi.org/10.1109/igarss55030.2025.11243009>
- [R8] Gao et al., *YOLD*, TGRS 2026 — <https://doi.org/10.1109/tgrs.2026.3660635>
- [R9] *Mask focal loss*, 2024 — <https://arxiv.org/abs/2212.11542>
- [R10] Xin et al., *OCDet* — <https://arxiv.org/abs/2411.15653>
- [R11] Xu et al., *RFLA*, ECCV 2022 — <https://arxiv.org/abs/2208.08738>
- [R12] Xu et al., *NWD-RKA and AI-TOD-v2*, ISPRS J. 2022 — <https://arxiv.org/abs/2206.13996>; AI-TOD-v2 counts in [aerial-dataset.md](../datasets/aerial-dataset.md)
- [R13] Liu et al., *YOLC* — <https://arxiv.org/abs/2404.06180>
- [R14] Zhang et al., *DARK* — <https://arxiv.org/abs/1910.06278>
- [R15] Li et al., *SimCC* — <https://arxiv.org/abs/2107.03332>
- [R16] Cheng et al., *HigherHRNet* — <https://arxiv.org/abs/1908.10357>
- [R17] *SDANet*, TIP 2023 — <https://doi.org/10.1109/tip.2023.3251026>
- [R18] Guo et al., *HANet* ("Save the Tiny, Save the All"), TCSVT 2023 — <https://doi.org/10.1109/tcsvt.2023.3284161>
- [R19] *Small Object Detection for Birds with Swin Transformer* — <https://arxiv.org/abs/2511.22310>
