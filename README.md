# tiny-object-detection

Research on detecting tiny objects in images.

We study how well existing object detectors handle tiny objects (a few pixels
across), starting from point-based detectors such as CenterNet. We benchmark
them on three datasets, then try to improve them. The full project context,
goals and open questions are in [CLAUDE.md](CLAUDE.md). Read it first; it is
also what Claude uses as its instructions in this repo.

## Repository layout

| Path | What goes there |
|---|---|
| `CLAUDE.md` | Shared project context and working rules |
| `docs/datasets/` | Dataset research: one file per dataset choice, plus the final decision in `selection.md` |
| `docs/literature/` | Paper notes and the paper log (papers tied to our chosen datasets and models; the rest in its archive) |
| `docs/models/` | Model research: which models we compare and why |
| `docs/` | Other research notes and decisions (e.g. `model-selection.md`) |
| `models/` | One folder per chosen model: how to run it (`README.md`), details (`about.md`) and our results (`results.md`) |
| `scripts/` | Analysis, inference and evaluation scripts, by folder (see [scripts/README.md](scripts/README.md)) |
| `data/`, `checkpoints/`, `outputs/` | Datasets, model weights and experiment outputs. **Not tracked by git** |

## How we work

- Tasks are GitHub issues in this repository.
- Work on a branch named `<type>/<short-topic>` (`docs`, `feat`, `fix` or
  `exp`), never directly on `main`.
- Open a pull request into `main`, and get another contributor to review it
  before merging. Reference the issue with `refs #N`.
- Never commit datasets, annotations or weights; put them in `data/`,
  `checkpoints/` or `outputs/`.

## Scripts

`scripts/data_stats/coco_size_stats.py` reports object size shares for any COCO-format
annotation file, in AI-TOD size bins (box size) and COCO size bins (mask area):

```bash
python3 scripts/data_stats/coco_size_stats.py data/coco/annotations/instances_val2017.json
```

`scripts/data_stats/aerial_size_stats.py` reports object sizes, density, image resolution
and CenterNet target statistics for aerial datasets in their native annotation
formats (COCO JSON, VisDrone, DOTA, xView, SODA-A):

```bash
python3 scripts/data_stats/aerial_size_stats.py --format coco --name "AI-TOD-v2 val" data/ai-tod-v2/aitodv2_val.json
```

`scripts/data_stats/detection_cap_stats.py` counts how many objects a detector can't
find because it keeps too few detections per image (for caps of 100, 128,
300, 900 and 1,500):

```bash
python3 scripts/data_stats/detection_cap_stats.py data/ai-tod-v2/aitodv2_test.json
```
