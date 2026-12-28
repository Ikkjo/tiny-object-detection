# What came after "Objects as Points"

This is a review of the work that cites CenterNet ("Objects as Points", Zhou
et al., 2019) [C1]: where the idea went, what people changed in CenterNet
itself, and what has been tried for tiny objects. It is the first step towards
choosing the problem we work on: something in CenterNet's architecture,
computation or assumptions that we change and test.

Every claim has a source in [section 7](#7-sources). Citation counts come
from OpenAlex and were read on 25 November 2026; they change over time.
**TBD** means we haven't checked it against the paper itself, and *(est.)*
means we worked it out ourselves.

## Short answer

- **The paper is cited about 4,800 times** [C2]. Most citing papers only
  mention CenterNet as an anchor-free example. 333 mention CenterNet in their
  title or abstract, and 113 mention tiny objects [C3].
- **Where the idea went:** the most-cited follow-ups use "an object is its
  centre point" outside 2D detection: tracking (CenterTrack, FairMOT), 3D
  detection (CenterPoint) and keypoint variants (CenterNet triplets,
  CenterNet++) [C2].
- **Changes to CenterNet for tiny objects come mostly from one group**
  (Gao and colleagues): YOLC (2024), L-CenterNet (2025) and YOLD (2026). They
  raise the heatmap resolution, replace the Gaussian heatmap with distance
  maps, and zoom into dense regions. All three test on VisDrone and UAVDT,
  none on AI-TOD-v2 or SODA-D [C5], [C6], [C7].
- **The heatmap itself has been studied far more in pose estimation than in
  detection.** Pose papers showed that turning a coordinate into a low-
  resolution heatmap and back loses accuracy, and fixed it with sub-pixel
  encoding and decoding (DARK), higher-resolution heatmaps (HigherHRNet) or
  coordinate classification (SimCC) [C12], [C13], [C14]. In our searches we
  found no paper that applies these to CenterNet for tiny objects.
- **Most CenterNet papers in efficiency and applications are "CenterNet plus
  a module"** for one domain (crops, ships, defects). They are useful as
  examples, not as a research line.

## 1. How we found these papers

**Main tool: OpenAlex**, a free and open index of scholarly papers with an
API. Its `cites:` filter lists every indexed paper that cites a given paper,
and it can combine that with a search of titles and abstracts and sort by
citation count. We used these queries (OpenAlex ID of "Objects as Points":
`W2935837427`):

| Query | Results |
|---|---|
| [All citing papers, most cited first](https://api.openalex.org/works?filter=cites:W2935837427&sort=cited_by_count:desc) | 4,720 |
| [Citing papers that mention "CenterNet"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:centernet&sort=cited_by_count:desc) | 333 |
| [... that mention "tiny object"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:tiny%20object&sort=cited_by_count:desc) | 113 |
| [... "small object heatmap"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:small%20object%20heatmap&sort=cited_by_count:desc) | 24 |
| [... "gaussian heatmap center"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:gaussian%20heatmap%20center&sort=cited_by_count:desc) | 23 |
| [... "centernet lightweight"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:centernet%20lightweight&sort=cited_by_count:desc) | 48 |
| [... "dense aerial"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:dense%20aerial&sort=cited_by_count:desc) | 79 |
| [... "keypoint detection anchor-free"](https://api.openalex.org/works?filter=cites:W2935837427,title_and_abstract.search:keypoint%20detection%20anchor-free&sort=cited_by_count:desc) | 36 |

Opening a link shows the results as JSON; adding `&per-page=100&page=2`
pages through them. Words in a search must all appear, so broad terms work
better than long phrases.

**Then web searches** for papers that matter but may not cite CenterNet,
mainly heatmap work in pose estimation, and for details of the papers we
kept.

**Other ways to do the same by hand:**

- **Google Scholar:** "Cited by" under the paper, then tick "Search within
  citing articles". Wider coverage than OpenAlex, but no export or sorting by
  topic.
- **Semantic Scholar:** the paper's page lists citing papers and marks
  "highly influential citations", the ones that build on the method rather
  than just mention it. This is the most useful filter for our purpose; its
  API was not reachable from our environment, so worth a look by hand.
- **Connected Papers or Litmaps:** draw the citation graph and show clusters
  of related work.

**Limits:** OpenAlex searches titles and abstracts only, so a paper that
changes CenterNet without saying "CenterNet" in its abstract can be missed.
Its citation counts differ from Google Scholar's. We read abstracts and, for
the most relevant papers, the method and results sections; reading level is
given per paper.

## 2. Where the idea went

The most-cited papers that cite "Objects as Points" [C2]:

| Direction | Papers (citations) | What they took from CenterNet |
|---|---|---|
| Tracking | FairMOT (2,408), CenterTrack, "Tracking Objects as Points" (1,804), ByteTrack (4,235) | Detect each object as a centre; CenterTrack adds the previous frame and a heatmap of previous centres as input [C8] |
| 3D detection | CenterPoint (3,089), CenterNet3D, Center3D, BEV detectors | Centres on a bird's-eye-view map instead of the image [C9] |
| Keypoint detectors | CenterNet: Keypoint Triplets (4,687), CenterNet++ (136), Corner Proposal Network (145) | Add a centre keypoint to corner detection; a different "CenterNet" from ours |
| Anchor-free and one-stage detectors | FCOS (TPAMI version), ATSS, YOLOX, TOOD, RTMDet, VarifocalNet | Cite CenterNet among related anchor-free work (**TBD**: how each uses it) |
| Transformers | DETR (26,298), Deformable/DAB/Conditional DETR, Grounding DINO | Cite it among related detectors (**TBD**: how each uses it) |

So the idea spread mainly to other tasks. Within 2D detection, our reading
of this list is that the field moved on to FCOS-style dense detectors and
DETR-style detectors; CenterNet's own recipe (one Gaussian peak per object at stride 4) was changed mainly by its
author (CenterNet Update, in the CenterNet2 paper [C10]) and in
application papers.

## 3. Changes to CenterNet itself, by part

### 3.1 Training target (the heatmap)

| Paper | Year | What it changes | Tested on | Read |
|---|---|---|---|---|
| TTFNet [C11] | 2020 | Elliptical Gaussian that scales with the box; box regression from a Gaussian area instead of one pixel | COCO | tables |
| CenterNet Update [C10] | 2021 | More positive pixels (the 3×3 centre region), GIoU box loss, FPN levels | COCO | via MMDetection docs |
| M-CenterNet [C4] | 2021 | Several centre points per tiny object | AI-TOD (v1) | abstract |
| Mask focal loss [C15] | 2024 | Changes the Gaussian's σ so small objects get a stronger heatmap response | Crowd counting | snippet |
| Gaussian assignment (GA) [C16] | 2024 | Models boxes as 2-D Gaussians to give tiny objects more positive samples; for single- and multi-stage detectors | Four tiny-object datasets (**TBD** which) | abstract |
| OCDet [C17] | 2024 | Heatmap targets derived from the box ("generalized centerness") instead of a fixed Gaussian | Centre detection on edge NPUs | abstract |
| L-CenterNet [C6] | 2025 | Replaces the Gaussian heatmap with point-supervised inverse-square distance-transform maps; NWD box loss | VisDrone2021, UAVDT | abstract |
| YOLD [C7] | 2026 | Distance-transform maps instead of heatmaps; a box loss weighted by object area | VisDrone, UAVDT, DTOD | abstract |

### 3.2 Output resolution and peak decoding

- **YOLC** raises the heatmap to the full input resolution with one
  convolution and two transposed convolutions, because at stride 4 "small
  objects collapse into only a few or even a single point". It also smooths
  the heatmap with a Gaussian filter before finding peaks, to suppress
  duplicate peaks. On VisDrone val, CenterNet with HRNet scores 29.1 AP and
  YOLC without cropping 35.5 AP, but the paper doesn't separate how much comes
  from the heatmap resolution [C5].
- **Pose estimation solved the same problem in three ways:**
  - *HigherHRNet* adds a stride-2 heatmap by transposed convolution, which
    helps small persons most [C12].
  - *DARK* shows that the standard way of turning a coordinate into a heatmap
    rounds it to the grid ("quantisation error"), and fixes both directions:
    a Gaussian centred at the exact sub-pixel position, and a decoding that
    fits the peak's shape [C13].
  - *SimCC* drops the 2-D heatmap and classifies x and y separately into
    sub-pixel bins, which helps most at low resolution [C14].
- **CenterNet's own answer** is the offset head, which predicts the rounding
  error at each centre [C1]. Its heatmap target is still centred on the
  rounded cell, and its peaks are found with a 3×3 max-pool.
- **In our searches we found no paper that applies DARK-style encoding,
  decoding or coordinate classification to CenterNet for tiny objects.**
  (Searches: "CenterNet unbiased heatmap encoding sub-pixel small objects",
  "CenterNet heatmap max pooling dense small objects" [C3].)

### 3.3 Backbone, neck and head

Mostly "CenterNet plus a module" for one application, for example
Feature-Enhanced CenterNet for small objects in remote sensing (2022),
FII-CenterNet for traffic objects (2021), FRM-hm, a heatmap refinement block
for small birds (+2.16 AP) (2026), and CenterNet with a Swin neck for small
birds (2023) [C3], [C18], [C19]. YOLC uses HRNet instead of Hourglass-104
[C5]. These don't change how CenterNet works, so they are less useful as a
research problem.

### 3.4 Efficiency and small devices

| Paper | What it does |
|---|---|
| MobileCenterNet, Mobile CenterNet for embedded detection, CenterNet-TensorRT [C3] | Light backbones and TensorRT deployment, for single applications |
| CoDeNet (FPGA, 2021) [C3] | Input-adaptive detection on embedded FPGAs |
| Spiking CenterNet (2024) [C3] | A spiking neural network version, trained by distillation |
| OCDet (2024) [C17] | Centre detection on NPUs with MobileNetV4; 64% lower NPU latency than YOLO11 for centre detection |

None of these targets tiny objects. CenterNet suits small devices because it
needs no NMS and has one output resolution, but a heatmap at stride 4 (or
higher, as YOLC uses) is also the most expensive part of the head. **TBD**:
whether anyone measured how quantisation (INT8) affects tiny-object heatmaps.

### 3.5 Large images and uneven object density

Aerial and street images are often too large for a backbone, and objects
cluster in a few regions. Methods built on CenterNet use its heatmap as a
density map to decide where to zoom in:

| Paper | How it picks regions | Cost reported |
|---|---|---|
| YOLC [C5] | Thresholds the heatmap, finds the densest grid cells, merges them and re-detects the top k crops at higher resolution | 0.179 s per image without crops, 0.716 s with three crops (RTX 2080 Ti) |
| L-CenterNet [C6] | "Clustered Region Mining" | **TBD** |
| YOLD [C7] | "Dense Region Extraction" | **TBD** |
| Coarse-to-fine framework [C20] | A light detector finds small-object centres on a downsampled image, then clusters them into chips for a second detector | **TBD** |

Related methods that don't build on CenterNet: ClusDet, DMNet (density maps)
and SAHI (slicing) [C5], [C21].

## 4. What has been done for tiny objects with CenterNet

| Paper | Year | What changes | Datasets | Code |
|---|---|---|---|---|
| CenterNet on aerial imagery [C22] | 2019 | Plain CenterNet (Hourglass-104) | VisDrone2019 | — |
| M-CenterNet [C4] | 2021 | Multiple centres per object | AI-TOD | not found |
| YOLC [C5] | 2024 | Full-resolution heatmap, heatmap-guided crops, GWD box loss, HRNet | VisDrone2019, UAVDT | [dawn-ech/YOLC](https://github.com/dawn-ech/YOLC) |
| L-CenterNet [C6] | 2025 | Distance-transform maps, region mining, NWD loss | VisDrone2021, UAVDT | "will be released" |
| YOLD [C7] | 2026 | Distance-transform maps, dense region extraction, area-weighted loss | VisDrone, UAVDT, DTOD | **TBD** |
| FRM-hm [C19] | 2026 | Heatmap refinement block | FBD-SV-2024 (birds) | **TBD** |
| Swin CenterNet for birds [C18] | 2023 | Swin neck, small windows | SOD4SB | **TBD** |

No paper in this list reports CenterNet results on AI-TOD-v2. On SODA-D, the
SODA benchmark reports plain CenterNet at 21.5 AP and 5.1 AP_eS [C23].

## 5. Gaps we could work on

Each gap is a possible problem for us; G1–G4 and G6 are explained in more
detail in [centernet-tiny-object-problems.md](centernet-tiny-object-problems.md).
"Our numbers" are from our own
measurements in [aerial-dataset.md](../datasets/aerial-dataset.md) and
[`detection_cap_stats.py`](../../scripts/data_stats/detection_cap_stats.py).

| # | Gap | Why it matters for tiny objects | Done so far | Fits one GPU? |
|---|---|---|---|---|
| G1 | **Heatmap encoding and decoding.** Sub-pixel targets and decoding (DARK-style) or coordinate classification (SimCC-style) in CenterNet | At stride 4, 67% of AI-TOD-v2 objects get a one-pixel target, and the target is centred on a rounded cell (our numbers) | Solved in pose estimation [C13], [C14]; not found for CenterNet on tiny objects | Yes: changes the target and decoder only *(est.)* |
| G2 | **Which target shape suits tiny objects.** Gaussian vs elliptical (TTFNet) vs distance transform (L-CenterNet, YOLD) vs Gaussian assignment (GA), compared on the same backbone | Each paper tests its own target with its own backbone and tricks, on VisDrone/UAVDT | Single-method papers [C6], [C7], [C11], [C16]; no controlled comparison found | Yes *(est.)* |
| G3 | **Output stride vs cost.** Stride 4 vs 2 vs 1, with FLOPs, memory and AP_vt/AP_t | YOLC's stride-1 heatmap helps, but its cost and its share of the gain weren't measured separately [C5] | Pose: HigherHRNet [C12] | Partly: stride 1 on 800×800 images is heavy *(est.)* |
| G4 | **Peak finding in dense scenes.** The 3×3 max-pool can merge neighbouring tiny objects | AI-TOD-v2 images have up to 2,667 objects (our numbers) | YOLC smooths the heatmap before decoding [C5]; no study found | Yes: decoding only; first measure how often neighbours collide *(est.)* |
| G5 | **Large images.** Fitting SODA-D (3407×2470 on average) or large aerial images into a backbone without losing tiny objects, using CenterNet's heatmap to choose where to look | Resizing loses tiny objects; tiling wastes compute on empty areas | YOLC, L-CenterNet, YOLD on VisDrone/UAVDT [C5]–[C7]; costs grow with the number of crops | Yes, but more engineering *(est.)* |
| G6 | **Small devices.** CenterNet for tiny objects under a compute budget (light backbone, INT8) | The stride-4 heatmap is the expensive part; no NMS is a plus | Efficiency papers don't target tiny objects [C3], [C17] | Yes for measurement; a real device would need hardware |

G1 and G2 are the closest to "look differently at a principle CenterNet
took" and need the least compute. G3 and G4 are good supporting studies for
either. G5 and G6 are more engineering-heavy but match the "huge pictures"
and "smaller device" ideas.

## 6. Point-based tiny-object methods we can run without training

For the inference baselines (CLAUDE.md, current plan), these are the methods
that build on "an object is a point" and target tiny objects, sorted by
whether released weights let us run them as they are. Checked on 19 December
2026 from each repository's README; we haven't downloaded any weights yet.

| Method | How it uses points | Released weights | Can we run it on AI-TOD-v2 test? | Source |
|---|---|---|---|---|
| TTFNet-GA (DarkNet-53) | CenterNet-family detector (TTFNet) with Gaussian assignment | Yes, trained on AI-TOD: 21.8 AP, 10.3 AP_vt | Yes. Trained on AI-TOD **v1** train, and its published numbers are on the v1 **val** split: the training logs shipped with the weights evaluate on `instances_val2017.json` (2,804 images) and date from early 2022, before AI-TOD-v2 (found 22 December 2026; [baseline-runs-design.md](../specs/baseline-runs-design.md#group-b-trained-on-ai-tod)). Both versions have the same images and the same train/test split, so there is no overlap with test; only the labels differ | [C16], [C24], [S4 in aerial-dataset.md](../datasets/aerial-dataset.md) |
| TTFNet-MiTB1-GA | The same with a transformer backbone (MiT-B1) | Yes, AI-TOD: 24.2 AP, 10.4 AP_vt | Yes, same caveat. Also a CNN vs transformer comparison under the point formulation | [C16], [C24] |
| RFLA (Faster R-CNN or FCOS) | Gaussian receptive field matched to the box Gaussian | A "pretrained models" OneDrive link, dead: issues [#37](https://github.com/Chasel-Tsui/mmdet-rfla/issues/37), [#73](https://github.com/Chasel-Tsui/mmdet-rfla/issues/73), [#75](https://github.com/Chasel-Tsui/mmdet-rfla/issues/75), [#76](https://github.com/Chasel-Tsui/mmdet-rfla/issues/76) | No (checked 22 December 2026) | [C25] |
| Point Teacher | Trained from point labels only | Configs for AI-TOD-v2; whether weights are released is **TBD** | Only if weights exist | [C26] |
| YOLC | CenterNet with a full-resolution heatmap and heatmap-guided crops | Yes, trained on VisDrone | On VisDrone val as published. **Not on AI-TOD-v2 test:** 1,314 of its images (9.4%) are cut from VisDrone train and val images (measured, [`aitod_source_overlap.py`](../../scripts/data_stats/aitod_source_overlap.py)), so YOLC has seen those scenes in training | [C5] |
| DSFNet, HiEUM | CenterNet-style heads for satellite video | Yes, on their satellite-video data (RsCarData) | No: they take several video frames as input. Only on their own data | [C27], [C28] |
| HANet, M-CenterNet, L-CenterNet, YOLD, CKDNet | Centre or corner keypoints for tiny objects | No code or weights found | No | [C4]–[C7] |

For comparison, two DETR-style detectors (not point-based) release weights
trained on AI-TOD-v2: DQ-DETR, 30.2 AP [C29], and Dome-DETR-L, 34.6 AP in
its paper and 34.7 in its README
([paper](https://arxiv.org/abs/2505.05741),
[code](https://github.com/RicePasteM/Dome-DETR)). Dome-DETR-L is the
strongest published model we could run as it is; we reproduced its 34.7 AP
(22 December 2026).

**Overlap with the source datasets.** AI-TOD-v2 images are cut from DOTA,
xView, VisDrone, Airbus-Ship and DIOR. Any model trained on one of those
(rather than on AI-TOD-v2 trainval) may have seen AI-TOD-v2 test scenes:
1,314 test images come from VisDrone train/val and 1,154 have DOTA-style
names (measured). COCO-trained models are not affected.

## 7. Sources

- [C1] Zhou et al., *Objects as Points* — <https://arxiv.org/abs/1904.07850>
- [C2] OpenAlex, papers citing "Objects as Points" (W2935837427), sorted by citations — <https://api.openalex.org/works?filter=cites:W2935837427&sort=cited_by_count:desc>
- [C3] OpenAlex keyword queries within the citing papers, listed in section 1
- [C4] Wang et al., *Tiny Object Detection in Aerial Images* (AI-TOD, M-CenterNet), ICPR 2021 — <https://doi.org/10.1109/icpr48806.2021.9413340>
- [C5] Liu et al., *YOLC: You Only Look Clusters for Tiny Object Detection in Aerial Images*, T-ITS 2024 — <https://arxiv.org/abs/2404.06180>
- [C6] Shang, Gao, Dong, *L-CenterNet: A Localization-Based Approach for Aerial Tiny Object Detection*, IGARSS 2025 (abstract via OpenAlex) — <https://doi.org/10.1109/igarss55030.2025.11243009>
- [C7] Gao et al., *YOLD: You Only Look Denseness for Tiny Object Detection in Aerial Images*, TGRS 2026 (abstract via OpenAlex) — <https://doi.org/10.1109/tgrs.2026.3660635>
- [C8] Zhou et al., *Tracking Objects as Points* (CenterTrack) — <https://arxiv.org/abs/2004.01177>
- [C9] Yin et al., *Center-based 3D Object Detection and Tracking* (CenterPoint) — <https://arxiv.org/abs/2006.11275>
- [C10] Zhou et al., *Probabilistic two-stage detection* (CenterNet2, CenterNet Update) — <https://arxiv.org/abs/2103.07461>; MMDetection CenterNet README — <https://github.com/open-mmlab/mmdetection/tree/main/configs/centernet>
- [C11] Liu et al., *Training-Time-Friendly Network for Real-Time Object Detection* (TTFNet) — <https://arxiv.org/abs/1909.00700>
- [C12] Cheng et al., *HigherHRNet: Scale-Aware Representation Learning for Bottom-Up Human Pose Estimation*, CVPR 2020 — <https://arxiv.org/abs/1908.10357>
- [C13] Zhang et al., *Distribution-Aware Coordinate Representation for Human Pose Estimation* (DARK), CVPR 2020 — <https://arxiv.org/abs/1910.06278>
- [C14] Li et al., *SimCC: A Simple Coordinate Classification Perspective for Human Pose Estimation*, ECCV 2022 — <https://arxiv.org/abs/2107.03332>
- [C15] *Mask focal loss: a unifying framework for dense crowd counting with canonical object detection networks*, 2024 — <https://arxiv.org/abs/2212.11542>
- [C16] Zhang et al., *Label Assignment Matters: A Gaussian Assignment Strategy for Tiny Object Detection*, TGRS 2024 — <https://doi.org/10.1109/tgrs.2024.3430071>; code <https://github.com/zf020114/GaussianAssignment>
- [C17] Xin et al., *OCDet: Object Center Detection via Bounding Box-Aware Heatmap Prediction on Edge Devices with NPUs*, 2024 — <https://arxiv.org/abs/2411.15653>
- [C18] Huo et al., *Small Object Detection for Birds with Swin Transformer*, MVA 2023 — <https://arxiv.org/abs/2511.22310>
- [C19] Yao et al., *FRM-hm: Heatmap Refinement for Small Object Detection in Center-based Detectors*, JAIT 2026 (abstract via OpenAlex) — <https://doi.org/10.12720/jait.17.10.1950-1966>
- [C20] *A Coarse to Fine Framework for Object Detection in High Resolution Image*, 2023 — <https://arxiv.org/abs/2303.01219>
- [C21] Akyon et al., *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection* (SAHI) — <https://arxiv.org/abs/2202.06934>
- [C22] *Object detection on aerial imagery using CenterNet*, 2019 — <https://arxiv.org/abs/1908.08244>
- [C23] Cheng et al., *Towards Large-Scale Small Object Detection: Survey and Benchmarks* (SODA), Table 6, via our paper log — [paper-log.md](paper-log.md)
- [C24] Gaussian Assignment code and trained models — <https://github.com/zf020114/GaussianAssignment>
- [C25] RFLA code (mmdet-rfla) and pretrained models link — <https://github.com/Chasel-Tsui/mmdet-rfla>
- [C26] Point Teacher code — <https://github.com/ZhuHaoranEIS/Point-Teacher>; paper <https://arxiv.org/abs/2412.05837>
- [C27] DSFNet code and weights — <https://github.com/ChaoXiao12/Moving-object-detection-DSFNet>
- [C28] HiEUM code and weights — <https://github.com/ChaoXiao12/Moving-object-detection-in-satellite-videos-HiEUM>
- [C29] DQ-DETR code and weights — <https://github.com/hoiliu-0801/DQ-DETR>; 30.2 AP from [aerial-dataset.md](../datasets/aerial-dataset.md)
