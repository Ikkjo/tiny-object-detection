# Replacement for mmdet/ops/__init__.py in the Gaussian Assignment fork
# (github.com/zf020114/GaussianAssignment, commit 00f2aec), copied there by
# scripts/pod/setup_pod_groupb.sh.
#
# The fork's two extra ops are for rotated boxes: box_iou_rotated_differentiable
# (needs its sort_vertices CUDA extension built, which needs a CUDA 11 nvcc to
# match torch 1.10+cu113) and ml_nms_rotated (shipped only as a prebuilt
# CPython 3.7 .so). TTFNet-GA uses neither: it predicts horizontal boxes. The
# original file imports both unconditionally, so mmdet.core and mmdet.models
# fail to import without them. Here a missing op becomes None instead; calling
# it would raise TypeError, so a model that does need it cannot run silently.
try:
    from .ml_nms_rotated import ml_nms_rotated
except ImportError:
    ml_nms_rotated = None
try:
    from .box_iou_rotated_diff import box_iou_rotated_differentiable
except ImportError:
    box_iou_rotated_differentiable = None

__all__ = ['box_iou_rotated_differentiable', 'ml_nms_rotated']
