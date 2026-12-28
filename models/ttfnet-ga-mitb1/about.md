# TTFNet-GA with MiT-B1

TTFNet with Gaussian assignment (see
[TTFNet-GA DarkNet-53](../ttfnet-ga-darknet53/about.md)), with the MiT-B1
transformer backbone. With the DarkNet-53 version it is the only pair we
have of the same point-based detector on a CNN and on a transformer
backbone. How to run it: [README.md](README.md).

## Links

- **Paper:** Zhang et al., *Label Assignment Matters: A Gaussian Assignment
  Strategy for Tiny Object Detection*, TGRS 2024 —
  <https://doi.org/10.1109/tgrs.2024.3430071>
- **Code and weights:** <https://github.com/zf020114/GaussianAssignment>

## Properties

| Property | Value | Source |
|---|---|---|
| Parameters / FLOPs | 13.76 M counted in the checkpoint (backbone 13.15, head 0.61); FLOPs **TBD** | our count, [`scripts/evaluation/count_params.py`](../../scripts/evaluation/count_params.py) |
| Training | AI-TOD **train** split, 160k-iteration schedule; the released checkpoint is iteration 140,000 | config name and training log `20220106_145732.log`, shipped with the weights |

## Published results

| Dataset | Result | Source |
|---|---|---|
| AI-TOD (v1) **val** | 24.2 AP, 10.4 AP_vt | [README](https://github.com/zf020114/GaussianAssignment) |
| AI-TOD-v2 test | None | — |

The training log evaluates on the val split, as for DarkNet-53, and is
from January 2022, before AI-TOD-v2. Its last bbox mAP is 0.234, not the
README's 24.2; which evaluation gave 24.2 is **TBD**. Whether this log's
mAP is also at 100 detections per image, as in the DarkNet-53 log, was not
checked (**TBD**).
