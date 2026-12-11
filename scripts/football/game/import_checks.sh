#!/usr/bin/env bash
# Football game import checks + walker swap evals (GPU0). Card t_fe3da5c6.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
L=logs/football
mkdir -p $L football/eval/walker_swap
P="uv run scripts/football/game/gpu_play.py"
filt() { grep -v "^Module\|load on device\|^Warp\|^   \|^     \|Kernel cache" ; }
step=${1:-all}

if [[ $step == all || $step == repro ]]; then
  echo "== repro after refactor (velstand, model_1250 vs scripted, 512, seed 7000)"
  $P --blue football/runs/gpu-selfplay-from-v4-it950/model_1250.pt --red scripted --matches 512 --seed 7000 \
     --json football/eval/gpu/repro2_final1250_vs_scripted_s7000.json 2>&1 | filt | tail -1
fi
if [[ $step == all || $step == calib ]]; then
  for w in velstand avgvx; do
    echo "== calibration $w"
    uv run scripts/football/game/gpu_calibrate.py --walker $w --reps 32 \
       --json football/eval/walker_swap/calib_$w.json 2>&1 | filt | tail -15
  done
fi
if [[ $step == all || $step == swap ]]; then
  for w in velstand avgvx avgvx-nogetup; do
    for opp in scripted stand random; do
      echo "== $w: scripted vs $opp"
      $P --blue scripted --red $opp --matches 512 --seed 7000 --walker $w \
         --json football/eval/walker_swap/${w}_scripted_vs_${opp}.json 2>&1 | filt | tail -1
    done
  done
fi
