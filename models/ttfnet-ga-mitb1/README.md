# TTFNet-GA with MiT-B1: how to run

The same detector as [TTFNet-GA DarkNet-53](../ttfnet-ga-darknet53/), with
a transformer backbone (MiT-B1). Model details are in
[about.md](about.md) and our results in [results.md](results.md).

**Status:** run on AI-TOD-v2 test and AI-TOD v1 test, 22 December 2026.

Setup, data and the three runs are the same as for
[DarkNet-53](../ttfnet-ga-darknet53/README.md), with
`scripts/pod/run_groupb.sh ga-mitb1`, the config shipped with these weights
(`ttfnet_mitb1_aitod_160k_ctfocal2.py`) and `iter_140000.pth`
([Google Drive](https://drive.google.com/drive/folders/1DgwdTGERFZnyOpVMiKEuOcjpnskggLw3),
linked from the
[GaussianAssignment README](https://github.com/zf020114/GaussianAssignment)).
