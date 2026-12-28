#!/usr/bin/env bash
# Group B: detectors trained on AI-TOD, inference on the AI-TOD-v2 test set.
# Runs each model once with its repository's own test settings, scores every
# run with scripts/evaluation/evaluate.py (cocoapi-aitod) in the background, and for
# TTFNet-GA also runs at up to 1,500 detections per image and against the
# AI-TOD v1 test labels (same images; the published numbers are v1).
# Needs the envs from scripts/pod/setup_pod.sh and scripts/pod/setup_pod_groupb.sh.
# Usage (on the pod): bash scripts/pod/run_groupb.sh [dome dqdetr ga-darknet53 ga-mitb1]
set -uo pipefail

WS=/workspace
REPO=$WS/code/tiny-object-detection
O=$WS/outputs
C=$WS/checkpoints
AITOD=$WS/data/ai-tod-v2
V2=$AITOD/annotations/aitodv2_test.json
V1=$AITOD/annotations/aitod_test_v1_1.0.json
IMG=$AITOD/images/test
cd "$REPO"

score() {  # model run annotation-file
  local d=$O/$1/$2
  [ -f "$d/predictions.json" ] || { echo "no predictions for $1/$2"; return; }
  # aitod-fast gave the same 19 numbers as --kind aitod on the CenterNet
  # DLA-34 AI-TOD-v2 run (8.1M detections; max difference 3e-17) in 2 min
  # instead of more than an hour. It is installed in env-dome.
  # Runs in the foreground: one scoring of millions of detections takes up
  # to about 30 GB, and several at once went past the pod's 83 GB memory
  # limit and were killed.
  ( source $WS/envs/env-dome/bin/activate
    python scripts/evaluation/evaluate.py --ann "$3" --pred "$d/predictions.json" \
      --kind aitod-fast --out "$d/scores.json" > "$d/scores.txt" 2>&1
    echo "$(date +%H:%M) scored $1/$2: $(grep -m1 'Average Precision' "$d/scores.txt")" )
}

run_dome() {
  ( source $WS/envs/env-dome/bin/activate
    python scripts/inference/run_detr.py --family dome --model dome-detr-l \
      --code $WS/code/Dome-DETR --config configs/dome/Dome-L-AITOD.yml \
      --weights $C/dome-detr-l/aitod-l-best.pth --ann $V2 --images $IMG \
      --run aitod-test-repo-cfg --outputs $O ) > $O/dome-detr-l-aitod.out 2>&1
  score dome-detr-l aitod-test-repo-cfg $V2
}

run_dqdetr() {
  # main_aitod.py expects <root>/images/<split> and <root>/annotations/
  # aitodv2_<split>.json, and builds the trainval set even with --eval
  # (never iterated), so trainval points at the test files.
  local R=$WS/data/aitod-dq
  mkdir -p $R/images $R/annotations
  ln -sfn $IMG $R/images/test
  ln -sfn $IMG $R/images/trainval
  ln -sf $V2 $R/annotations/aitodv2_test.json
  ln -sf $V2 $R/annotations/aitodv2_trainval.json
  ( source $WS/envs/env-dqdetr/bin/activate
    python scripts/inference/run_detr.py --family dqdetr --model dq-detr-r50 \
      --code $WS/code/DQ-DETR --config config/DQ_5scale.py \
      --weights $C/dq-detr-r50/dqdetr_best305.pth --ann $V2 --images $IMG \
      --dq-root $R --run aitod-test-repo-cfg --outputs $O ) > $O/dq-detr-r50-aitod.out 2>&1
  score dq-detr-r50 aitod-test-repo-cfg $V2
}

run_ga() {  # model config weights
  local m=$1 cfg=$2 w=$3
  ( source $WS/envs/env-ga/bin/activate
    python scripts/inference/run_mmdet2.py --model $m --code $WS/code/GaussianAssignment --config $cfg --weights $w \
      --ann $V2 --images $IMG --run aitod-test-repo-cfg --outputs $O
    python scripts/inference/run_mmdet2.py --model $m --code $WS/code/GaussianAssignment --config $cfg --weights $w \
      --ann $V2 --images $IMG --K 1500 --run aitod-test-k1500 --outputs $O
    python scripts/inference/run_mmdet2.py --model $m --code $WS/code/GaussianAssignment --config $cfg --weights $w \
      --ann $V1 --images $IMG --run aitodv1-test-repo-cfg --outputs $O
  ) > $O/$m-aitod.out 2>&1
  score $m aitod-test-repo-cfg $V2
  score $m aitod-test-k1500 $V2
  score $m aitodv1-test-repo-cfg $V1
}

targets=("$@")
[ ${#targets[@]} -gt 0 ] || targets=(dome dqdetr ga-darknet53 ga-mitb1)
for t in "${targets[@]}"; do
  echo "$(date +%H:%M) start $t"
  case $t in
    dome) run_dome ;;
    dqdetr) run_dqdetr ;;
    ga-darknet53) run_ga ttfnet-ga-darknet53 \
        $C/ttfnet-ga-darknet53/ttfnet_darknet53_aitod_iou_mask_ban_alpha1.0a0.1_2x.py \
        $C/ttfnet-ga-darknet53/epoch_36.pth ;;
    ga-mitb1) run_ga ttfnet-ga-mitb1 \
        $C/ttfnet-ga-mitb1/ttfnet_mitb1_aitod_160k_ctfocal2.py \
        $C/ttfnet-ga-mitb1/iter_140000.pth ;;
    *) echo "unknown target $t" ;;
  esac
  echo "$(date +%H:%M) end $t"
done
wait
echo DONE_GROUPB
