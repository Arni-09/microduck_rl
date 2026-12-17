#!/usr/bin/env bash
# Safe local launcher for train_hier_gpu.py with a VRAM occupancy guard and log teeing.
#
# Usage:
#   scripts/football/game/run_local.sh --run-name R [--gpu 0|1] [--tmux] [--force] -- [train_hier_gpu args...]
#
# Example (GPU 0, RTX 5080):
#   scripts/football/game/run_local.sh --run-name sel2v2-beta0-s1 --gpu 0 --tmux -- \
#     --iters 250 --init football/runs/selector2v2-bc-hierdyn-s1/model_0.pt \
#     --n-per-team 2 --pitch 2.4 1.6 0.5 --walker avgvx-guard --kick-mode reach \
#     --opp-scripted hier-dribble --critic-warmup 15 --lineup-commit-s 0.6 --anchor-beta 0.0
set -euo pipefail

GPU=0
RUN_NAME=""
USE_TMUX=0
FORCE=0
MAX_USED_MIB=2048

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --tmux) USE_TMUX=1; shift ;;
    --force) FORCE=1; shift ;;
    --max-used-mib) MAX_USED_MIB="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "error: unknown flag $1 (pass trainer args after --)" >&2; exit 2 ;;
  esac
done

if [[ -z "$RUN_NAME" ]]; then
  echo "error: --run-name is required" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

if command -v nvidia-smi >/dev/null 2>&1; then
  USED="$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || echo "")"
  NAME="$(nvidia-smi --id="$GPU" --query-gpu=name --format=csv,noheader 2>/dev/null || echo "unknown")"
  if [[ -z "$USED" ]]; then
    echo "error: GPU $GPU not found by nvidia-smi" >&2
    exit 1
  fi
  echo "[local] GPU $GPU: $NAME (${USED} MiB used)"
  if [[ "$FORCE" -eq 0 && "$USED" -gt "$MAX_USED_MIB" ]]; then
    echo "error: GPU $GPU has ${USED} MiB used (> ${MAX_USED_MIB} MiB). Pass --force or pick another --gpu." >&2
    exit 1
  fi
fi

RUN_DIR="football/runs/${RUN_NAME}"
mkdir -p "$RUN_DIR"
LOG_FILE="${RUN_DIR}/train.log"

CMD=(env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 uv run python scripts/football/game/train_hier_gpu.py --run-name "$RUN_NAME" "$@")
printf '[local] cmd:'
printf ' %q' "${CMD[@]}"
printf '\n[local] log: %s\n' "$LOG_FILE"

if [[ "$USE_TMUX" -eq 1 ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "error: tmux not installed (omit --tmux or install tmux)" >&2
    exit 1
  fi
  SESS="md-${RUN_NAME//[^a-zA-Z0-9_-]/_}"
  SESS="${SESS:0:40}"
  if tmux has-session -t "$SESS" 2>/dev/null; then
    echo "error: tmux session '$SESS' already exists" >&2
    exit 1
  fi
  QUOTED="$(printf '%q ' "${CMD[@]}")"
  tmux new-session -d -s "$SESS" -c "$REPO_ROOT" "bash -lc '${QUOTED} 2>&1 | tee -a $(printf '%q' "$LOG_FILE")'"
  echo "[local] started tmux session '$SESS' (attach: tmux attach -t $SESS | stop cleanly: touch ${RUN_DIR}/STOP)"
else
  "${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"
fi
