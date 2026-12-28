# CLAUDE.md – Tiny Object Detection

Shared context for everyone working in this repo, and for Claude. Keep it up
to date when decisions change.

## What the project is

A research project on **tiny / small object detection**: how well existing
object detectors handle objects only a few pixels across, and how to improve
them.

The research so far has focused on point-based detectors (CornerNet,
CenterNet) as a starting point. The project is
**not limited to them**: any type of detector can be researched, benchmarked or
improved, including two-stage, one-stage, anchor-free and transformer-based ones.

We approach it like a research paper, methodically:

1. **Understand.** Know how detection evolved (sliding window → two-stage →
   single-stage → point-based). Know CornerNet and CenterNet in depth,
   especially their loss functions.
2. **Benchmark.** Run existing detectors of different types as baselines, on
   all three datasets (see Datasets).
3. **Improve existing detectors.** Change the formulation without retraining
   from scratch: loss, label assignment, output-resolution mapping, multi-scale,
   backbone.
4. **Train partially.** Fine-tune by unfreezing part of a pretrained detector,
   or add a new module or network on top of an existing one.
5. **Train a new model.** This is the last resort, only if the earlier steps show
   a clear reason it would help.

The final result is one of two outcomes, still to be decided:

- **A. Survey and benchmark.** Evaluate and analyse a set of models, then
  recommend the best ones for different tiny-object tasks.
- **B. Survey plus a new method.** Do A, then propose an improvement to an
  existing detector or a new architecture.

## Current plan (agreed with the professor, December 2026)

The core papers have been read. Next, in order.

**Datasets for this work: two, COCO and AI-TOD-v2.** COCO is the general
measure, and AI-TOD-v2 is the dataset focused purely on tiny objects.
SODA-D stays documented in `docs/datasets/` but is set aside for now
(decided 20 December 2026). `docs/datasets/selection.md` still lists three
datasets, pending team agreement.

What people did for tiny objects falls into two groups: **assignment rules**
(RFLA, NWD-RKA, DotD, GA: they change how training picks positives, not the
network) and **detectors** (TTFNet, YOLC, HANet, DQ-DETR).

1. **Inference baselines of the two point-based detectors, CenterNet and
   CornerNet, with the published COCO weights.** No training at this stage.
   - On COCO val: reproduce the published numbers, to check our setup.
   - On AI-TOD-v2 test: run the same COCO weights directly, with COCO classes
     mapped to AI-TOD classes (car, truck and bus → vehicle; boat → ship;
     person; airplane). Storage-tank, bridge, swimming-pool and wind-mill
     have no COCO class (2.1% of test objects). This measures how COCO-trained
     point detectors cope with tiny aerial objects. It is not comparable to
     published AI-TOD-v2 results, which all come from detectors trained on
     AI-TOD-v2 trainval.
   - Get to know the code and connect it to the papers.

   Training on AI-TOD-v2 comes later, when we change the method and need a
   trained reference to compare against.

   The professor also suggested VisDrone. It has published CornerNet and
   CenterNet results, so it can serve as an extra check.
2. **Benchmark what already exists:** detectors trained with those
   assignment rules, and tiny-object detectors such as TTFNet(-GA) and YOLC.
   Then go back through the CenterNet paper, part by part, comparing what
   each detector changed (`docs/literature/centernet-reading-guide.md`),
   before building a pool of ideas.

   **Survey modern tiny-object methods that treat objects as points.**
   Examples: centre-heatmap detectors (HANet, YOLC, M-CenterNet), satellite-video
   detectors (DSFNet, CKDNet), centre and Gaussian label assignment (DotD,
   NWD, RFLA) and point supervision (Point Teacher). Start from
   `docs/literature/centernet-follow-ups.md` and
   `docs/literature/centernet-tiny-object-problems.md`.
3. **Improve one of those approaches,** for example with a new training
   criterion. Measure the change against the baselines from step 1.

Speed is not a constraint at the start. Whether the point formulation has
structural limits, such as a CNN backbone suiting it better than a
transformer, is part of the question.

## Guiding principle

For every design choice in a paper, ask **why it was done that way** and
**whether it still makes sense for tiny objects**. The loss function, meaning
what each term does and why it exists, matters more than the code.

Reading checklist for each core paper:

- What does the network output (heatmaps, offsets, sizes, embeddings), and at
  what resolution?
- What is the full loss: every term, its weight, and the error it penalises?
- Why is each term needed, and what would break without it?
- What happens to that term when the object is only a few pixels wide?
- How are predictions mapped from the low-res output back to image pixels?

## Research directions under consideration

These are framed around CenterNet, but most apply to other detectors too:

1. **Loss and label assignment.** CenterNet has a single positive pixel per
   object, so the negative term dominates. Can the target be relaxed for tiny
   objects, for example with a different Gaussian radius, "anywhere inside the
   box", or receptive-field-based assignment like RFLA?
2. **Low-res grid → pixels.** CenterNet predicts on a downsampled grid (output
   stride 4) and corrects with an offset term. Is that mapping the bottleneck
   when an object is smaller than one grid cell?
3. **Multi-scale prediction.** Detect at several resolutions in parallel and
   merge the results.
4. **Backbone.** Are there structural reasons the point formulation suits CNNs
   better than transformers? Has anyone bridged the two?
5. **Weak supervision.** Can a less prescriptive training signal generalise
   better on tiny objects?

## Key papers

**Core:**
- Focal Loss (Lin et al., 2017)
- CornerNet (Law & Deng, 2018)
- Objects as Points / CenterNet (Zhou et al., 2019)

**Should read:**
- R-CNN, Fast R-CNN, Faster R-CNN
- YOLO
- RFLA (Xu et al., 2022)
- A CenterNet-based satellite-video vehicle detection paper (title still to be
  confirmed). Its loss is changed so the predicted point only has to fall
  inside the box.

**Skim:** HOG, SSD, FPN, Mask R-CNN, and DETR later on.

## Datasets

The dataset choice is tracked in issue #1. We use **three datasets, one of each
kind**:

1. **Reference benchmark**, like COCO: the general reference every detector
   reports on.
2. **Aerial images**: drone or satellite imagery.
3. **Ground-level images**: photos taken from the ground, such as street, driving or everyday
   scenes.

For the reference benchmark, the options are COCO or a standard benchmark more
specific to tiny objects.

Each dataset has its own research notes in `docs/datasets/`:
`reference-benchmark.md`, `aerial-dataset.md` and `ground-level-dataset.md`.

Each choice has a nominee and a runner-up, both documented with every field
from issue #1. Other shortlisted datasets need only enough to explain why they
were not chosen, and every reason for rejecting one must be backed by a sourced
fact.

Candidates so far:

- COCO, the general reference; CenterNet reports its results on it
- VisDrone, drone imagery with many small objects
- A satellite-video dataset (details still to be confirmed)
- AI-TOD / AI-TOD-v2, the closest thing to a standard tiny-object benchmark
- SODA-D and SODA-A
- TinyPerson
- SOD4SB
- Others; see `docs/datasets/`

Definitions of "tiny" differ between papers: COCO "small" is under 32×32 px, and
AI-TOD "tiny" is under 16×16 px. Always state which definition a number uses.

## How we work

- **Tasks** are GitHub issues in this repository. Work within an
  issue may be split between people; the split can change from issue to issue.
- **Research notes** go in `docs/`:
  - research notes, one file per topic, named after what they cover rather than
    after a person or track, e.g.
    `docs/datasets/reference-benchmark.md`
  - the paper log, `docs/literature/paper-log.md`: the papers tied to the
    datasets and models we chose, with the datasets and models each uses.
    Every other paper we read goes in `docs/literature/paper-log-archive.md`
  - final decisions in `docs/datasets/selection.md` and `docs/model-selection.md`
- **Models** we benchmark each get a folder in `models/` (see
  `models/README.md`): `README.md` says how to run the model, `about.md` has
  its details with sources, and `results.md` has our results. Every command in
  a model's `README.md` comes from that model's own docs, with a link, and
  untried steps are marked. Weights go in `checkpoints/<model folder>/` and
  raw outputs in `outputs/<model folder>/`, never in `models/`.
- **Scripts** go in `scripts/`, in the subfolder for their job (`data_stats/`,
  `inference/`, `evaluation/`, `common/`, `pod/`, `patches/`; see
  `scripts/README.md`, and add new scripts to its tables), each with a
  docstring saying what it does and how to run it. Any number in the notes that
  we computed ourselves should come from a script in the repo, so it can be
  reproduced.
- **Framework:** PyTorch where possible, so results are comparable. CenterNet
  code is the official implementation or MMDetection.
- **Hardware:** a GPU rented on RunPod when a run needs one (the Mac used for
  development has no NVIDIA GPU). Which GPU and how much VRAM: **TODO**.

### Git workflow

- `main` holds reviewed work only. Nobody commits to it directly.
- One branch per piece of work, named `<type>/<short-topic>`, e.g.
  `docs/reference-benchmark-dataset` or `feat/centernet-baseline`. Types:
  `docs`, `feat`, `fix`, `exp` (experiments).
- Open a pull request into `main`. Another contributor reviews it before it is merged.
- Reference the issue in commit messages and PR descriptions with `refs #N`
  (or `closes #N` when the PR finishes the issue).
- **Never commit datasets, annotation files, model weights or experiment
  outputs.** Keep them in `data/`, `checkpoints/` and `outputs/`, which are
  ignored by git (see `.gitignore`). Write down in the notes where each file
  came from instead.

## Instructions for Claude

- Every factual claim about a paper or dataset (sizes, counts, licences,
  results) needs a source link. If something isn't verified, mark it **TBD**,
  and mark derived numbers *(est.)*. Never fill a gap with a guess.
- Read the actual paper or repository rather than relying on search snippets
  wherever possible.
- When discussing a method, follow the guiding principle: explain why each
  design choice exists and whether it holds for tiny objects.
- Show changes for review before committing. Never commit, push, or comment on
  GitHub issues without the author's explicit go-ahead.
- Keep this file current when a decision is made. Record the decision
  and the reason for it.
- Ask before downloading anything. Downloads go in `data/` or outside the repo,
  never into tracked folders.
- Follow the git workflow above: work on a branch, never on `main`.

## Open questions

- Outcome A or B (see above)
- Target GPU and VRAM
- Real-time speed or offline accuracy?
- Title of the satellite-video CenterNet paper
