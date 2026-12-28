#!/usr/bin/env bash
# Build env-modern and the CenterNet checkout on a RunPod pod.
# Everything lives on the network volume at /workspace, so a new pod
# only needs `source /workspace/envs/env-modern/bin/activate`.
# Usage: bash scripts/pod/setup_pod.sh   (from /workspace/code/tiny-object-detection)
set -euo pipefail

WS=/workspace
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CENTERNET_COMMIT=4c50fd3a46bdf63dbf2082c5cbb3458d39579e6c
MMDET_TAG=v3.3.0
COCOAPI_AITOD_COMMIT=44a230ae5197cb89bf9e5e62f313cac3ad30c7af

mkdir -p "$WS"/{code,envs,data,checkpoints,outputs}
command -v uv >/dev/null || pip install uv
# opencv-python (required by mmengine) needs libGL; cocoapi-aitod compiles C
if ! ldconfig -p | grep -q libGL.so.1 || ! command -v gcc >/dev/null; then
  apt-get update && apt-get install -y libgl1 libglib2.0-0 build-essential
fi

if [ ! -d "$WS/envs/env-modern" ]; then
  uv venv "$WS/envs/env-modern" --python 3.10
fi
# shellcheck disable=SC1091
source "$WS/envs/env-modern/bin/activate"
# One resolver call, so numpy, OpenCV and mmengine versions agree
uv pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html \
  torch==2.1.2 torchvision==0.16.2 mmcv==2.1.0 -r "$REPO/requirements-pod.txt"
# cocoapi-aitod: its _mask.pyx also names ../common/maskApi.c in a
# "# distutils: sources" line, which Cython 3 adds to setup.py's own
# common/maskApi.c, so the C file is compiled twice and linking fails; drop
# those lines. Its setup.py imports numpy at the top, so it is built in this
# environment (--no-build-isolation; hence setuptools and wheel in
# requirements-pod.txt).
cd "$WS/code"
if [ ! -d cocoapi-aitod ]; then
  git clone https://github.com/jwwangchn/cocoapi-aitod.git
fi
git -C cocoapi-aitod checkout -- . && git -C cocoapi-aitod checkout "$COCOAPI_AITOD_COMMIT"
sed -i '/^# distutils: sources/d; /^# distutils: include_dirs/d' \
  cocoapi-aitod/aitodpycocotools/aitodpycocotools/_mask.pyx
uv pip install --no-build-isolation ./cocoapi-aitod/aitodpycocotools
uv pip check

cd "$WS/code"
if [ ! -d CenterNet ]; then
  git clone https://github.com/xingyizhou/CenterNet.git
fi
git -C CenterNet checkout "$CENTERNET_COMMIT"
cp "$REPO/scripts/patches/centernet_dcn_v2.py" \
   CenterNet/src/lib/models/networks/DCNv2/dcn_v2.py

if [ ! -d mmdetection ]; then
  git clone --depth 1 --branch "$MMDET_TAG" https://github.com/open-mmlab/mmdetection.git
fi

# One line to source on every new pod: environment plus the torch cache
cat > "$WS/env.sh" <<ENVEOF
source $WS/envs/env-modern/bin/activate
export TORCH_HOME=$WS/torch-cache
ENVEOF

echo "--- checks"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import mmcv, mmdet; from mmcv.ops import CornerPool; print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__)"
python -c "import aitodpycocotools; print('aitodpycocotools ok')"
# Imports the detector factory the runner uses, and builds every CenterNet
# model once, which also downloads the ImageNet weights DLA and ResNet need
# into the torch cache (on the volume: TORCH_HOME below)
export TORCH_HOME="$WS/torch-cache"
python -c "
import sys
sys.path[:0] = ['$WS/code/CenterNet/src', '$WS/code/CenterNet/src/lib']
from detectors.detector_factory import detector_factory
from models.model import create_model
for arch in ['resdcn_18', 'resdcn_101', 'dla_34', 'hourglass']:
    create_model(arch, {'hm': 80, 'wh': 2, 'reg': 2}, 256 if 'dla' in arch else 64)
print('CenterNet detector factory and models ok')"
cd "$REPO" && python -m pytest
