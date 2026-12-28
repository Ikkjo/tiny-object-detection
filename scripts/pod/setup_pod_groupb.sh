#!/usr/bin/env bash
# Build the three Group B environments on a RunPod pod, one per code base:
#   env-dome    Dome-DETR   (RicePasteM/Dome-DETR, D-FINE based)
#   env-dqdetr  DQ-DETR     (hoiliu-0801/DQ-DETR, DINO based)
#   env-ga      TTFNet-GA   (zf020114/GaussianAssignment, MMDetection 2.19.0 fork)
# Each follows its repository's own install steps (README / install.sh /
# requirements), with the versions pinned here. Everything lives on the
# network volume at /workspace. The repositories must already be cloned at
# the commits below (the download step does that).
# Usage: bash scripts/pod/setup_pod_groupb.sh [dome|dqdetr|ga ...]   (default: all)
set -euo pipefail

WS=/workspace
CODE=$WS/code
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DOME_COMMIT=2dde3bc1946a3e9fad9abd0612b59fc39bd6b861
DQDETR_COMMIT=c5246797b111d7e5da9e6c20667fe0901aae35ba
GA_COMMIT=00f2aec9701c5d335de6ab304724fab040eb5100
COCOAPI_AITOD=$CODE/cocoapi-aitod   # pinned and patched by setup_pod.sh
# RTX 4090 is compute capability 8.9; nvcc in the pod image is CUDA 12.1
export TORCH_CUDA_ARCH_LIST="8.9"
export FORCE_CUDA=1
export UV_LINK_MODE=copy
command -v uv >/dev/null || pip install -q uv

check_commit() {  # repo dir, expected commit
  local got
  got=$(git -C "$1" rev-parse HEAD)
  [ "$got" = "$2" ] || { echo "$1 is at $got, expected $2"; exit 1; }
}

setup_dome() {
  # README: python 3.11.9, pip install -r requirements.txt (torch>=2.0.1).
  # The MSDeformAttn op is imported at model build, so it is compiled too.
  check_commit "$CODE/Dome-DETR" "$DOME_COMMIT"
  [ -d "$WS/envs/env-dome" ] || uv venv "$WS/envs/env-dome" --python 3.11
  source "$WS/envs/env-dome/bin/activate"
  uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    torch==2.4.0 torchvision==0.19.0 -r "$CODE/Dome-DETR/requirements.txt" \
    setuptools wheel ninja
  (cd "$CODE/Dome-DETR/src/zoo/dome/ops" && python setup.py build install)
  python -c "import torch, MultiScaleDeformableAttention, faster_coco_eval; print('env-dome ok', torch.__version__, torch.cuda.get_device_name(0))"
  deactivate
}

setup_dqdetr() {
  # install.sh: torch 2.4.0 cu124, cython, requirements.txt, cython 0.29.36,
  # aitodpycocotools, then build and test models/dqdetr/ops.
  # aitodpycocotools comes from our pinned cocoapi-aitod clone, not git HEAD.
  check_commit "$CODE/DQ-DETR" "$DQDETR_COMMIT"
  [ -d "$WS/envs/env-dqdetr" ] || uv venv "$WS/envs/env-dqdetr" --python 3.10
  source "$WS/envs/env-dqdetr/bin/activate"
  uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    torch==2.4.0 torchvision==0.19.0 cython==0.29.36 "numpy<2" setuptools wheel ninja
  uv pip install --no-build-isolation -r "$CODE/DQ-DETR/requirements.txt"
  # numpy<2: with numpy 2.2.6 here, aitodpycocotools built from source failed
  # at import ("numpy.dtype size changed ... Expected 96 from C header, got
  # 88"), even after a rebuild; with 1.26 it imports.
  uv pip install "numpy<2"
  uv pip install --no-build-isolation "$COCOAPI_AITOD/aitodpycocotools"
  # test.py's forward checks are what inference relies on; its gradient
  # check at 2,048+ channels needs more than 24 GB, so only the forward
  # checks and the small gradient checks are run here.
  (cd "$CODE/DQ-DETR/models/dqdetr/ops" && python setup.py build install && python -c "
import test
test.check_forward_equal_with_pytorch_double()
test.check_forward_equal_with_pytorch_float()
for c in [30, 32, 64, 71]:
    test.check_gradient_numerical(c, True, True, True)")
  python -c "import torch, MultiScaleDeformableAttention, aitodpycocotools; print('env-dqdetr ok', torch.__version__, torch.cuda.get_device_name(0))"
  deactivate
}

setup_ga() {
  # README: pytorch 1.10.0, numpy 1.21.2, mmcv-full >=1.3.17 (the fork's
  # mmdet 2.19.0 accepts mmcv <= 1.5.0), then `pip install -v -e .`.
  # torch 1.10.0+cu113 ships sm_86 kernels, which run on sm_89 (same major).
  check_commit "$CODE/GaussianAssignment" "$GA_COMMIT"
  [ -d "$WS/envs/env-ga" ] || uv venv "$WS/envs/env-ga" --python 3.8
  source "$WS/envs/env-ga/bin/activate"
  uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html \
    torch==1.10.0+cu113 torchvision==0.11.1+cu113 mmcv-full==1.5.0 \
    numpy==1.21.2 cython setuptools wheel
  uv pip install --no-build-isolation -r "$CODE/GaussianAssignment/requirements/runtime.txt"
  # Imported at load time by the fork but not in its requirements:
  # IPython (mmdet/models/losses/mask_iou_loss.py, a debugging import),
  # scipy (mmdet/models/losses/boundry_loss.py) and shapely
  # (DOTA_devkit/dota_utils.py, via mmdet/datasets/dota.py). Versions are
  # the last that support Python 3.8; numpy stays at the README's 1.21.2.
  uv pip install "ipython<8.13" "scipy==1.10.1" "shapely<2.1" "numpy==1.21.2"
  # Not `pip install -e .`: that builds the fork's rotated-box CUDA op, which
  # needs a CUDA 11 nvcc (the image has 12.1). TTFNet-GA doesn't use it, so
  # the source tree goes on the path instead, with the rotated ops made
  # optional (see scripts/patches/ga_mmdet_ops_init.py).
  cp "$REPO/scripts/patches/ga_mmdet_ops_init.py" "$CODE/GaussianAssignment/mmdet/ops/__init__.py"
  echo "$CODE/GaussianAssignment" \
    > "$(python -c 'import site; print(site.getsitepackages()[0])')/gaussian_assignment.pth"
  uv pip install --no-build-isolation "$COCOAPI_AITOD/aitodpycocotools"
  python -c "import torch, mmcv, mmdet; from mmcv.ops import nms; print('env-ga ok', torch.__version__, mmcv.__version__, mmdet.__version__, torch.cuda.get_device_name(0))"
  deactivate
}

targets=("$@")
[ ${#targets[@]} -gt 0 ] || targets=(dome dqdetr ga)
for t in "${targets[@]}"; do
  echo "=== setup $t"
  "setup_$t"
done
echo DONE_SETUP_GROUPB
