#!/usr/bin/env bash
# Run train_hier_gpu.py headlessly on Google Colab via `google-colab-cli` (no browser/notebook).
#
# Reuses Arni09/microduck-football-stage for checkpoints & logs (uploaded every --upload-every iters)
# and Arni09/mjlab-microduck-src/src-latest.tar.gz for code.
#
# Usage:
#   scripts/football/game/colab_train_hier.sh --run-name R [--gpu A100|L4|H100|G4] \
#     [--upload-every 25] [--stage-repo Arni09/microduck-football-stage] \
#     [--namespace Arni09] [--push-src] [--stage] [--keep] -- [train_hier_gpu args...]
#
# Example (pure from-scratch self-play on Colab A100):
#   scripts/football/game/colab_train_hier.sh --run-name sel2v2-scratch-s1 --gpu A100 --push-src -- \
#     --iters 250 --seed 1 --n-per-team 2 --pitch 2.4 1.6 0.5 --walker avgvx-guard \
#     --kick-mode reach --opp-scripted hier-dribble --critic-warmup 15 --lineup-commit-s 0.6 \
#     --anchor-beta 0.0 --save-every 25
set -euo pipefail

GPU="A100"
RUN_NAME=""
UPLOAD_EVERY=25
STAGE_REPO="Arni09/microduck-football-stage"
NAMESPACE="Arni09"
SOURCE_MODE="hf_tarball"
DO_PUSH_SRC=0
DO_STAGE=0
KEEP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --upload-every) UPLOAD_EVERY="$2"; shift 2 ;;
    --stage-repo) STAGE_REPO="$2"; shift 2 ;;
    --namespace) NAMESPACE="$2"; shift 2 ;;
    --source-mode) SOURCE_MODE="$2"; shift 2 ;;
    --push-src) DO_PUSH_SRC=1; shift ;;
    --stage) DO_STAGE=1; shift ;;
    --keep) KEEP=1; shift ;;
    --) shift; break ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *) echo "error: unknown flag $1 (pass trainer args after --)" >&2; exit 2 ;;
  esac
done

if [[ -z "$RUN_NAME" ]]; then
  echo "error: --run-name is required" >&2
  exit 2
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "error: 'colab' CLI not found. Install with: uv tool install google-colab-cli" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

TOKEN="${HF_TOKEN:-$(uv run python -c 'import huggingface_hub as h; print(h.get_token() or "")')}"
if [[ -z "$TOKEN" ]]; then
  echo "error: no HF token found (run 'hf auth login' or export HF_TOKEN=...)" >&2
  exit 1
fi

if [[ "$DO_STAGE" -eq 1 ]]; then
  HF_TOKEN="$TOKEN" uv run python scripts/football/game/hf_train_hier.py stage \
    --stage-repo "$STAGE_REPO" --run-name "$RUN_NAME" -- "$@"
fi
if [[ "$DO_PUSH_SRC" -eq 1 && "$SOURCE_MODE" == "hf_tarball" ]]; then
  HF_TOKEN="$TOKEN" uv run python scripts/football/game/hf_train_hier.py push-src --namespace "$NAMESPACE"
fi

SESS="md-${RUN_NAME//[^a-zA-Z0-9_-]/_}"
COLAB_ARGS=(
  run
  --gpu "$GPU"
  --timeout 0
  --session "$SESS"
  --env "HF_TOKEN=${TOKEN}"
  --env "COLAB_SOURCE_MODE=${SOURCE_MODE}"
  --env "COLAB_NAMESPACE=${NAMESPACE}"
)
if [[ "$KEEP" -eq 1 ]]; then
  COLAB_ARGS+=(--keep)
fi

echo "[colab-launch] session=$SESS gpu=$GPU run=$RUN_NAME upload_every=$UPLOAD_EVERY stage_repo=$STAGE_REPO"
echo "[colab-launch] checkpoints -> https://huggingface.co/${STAGE_REPO}/tree/main/runs/${RUN_NAME}"
exec colab "${COLAB_ARGS[@]}" scripts/football/game/_colab_bootstrap.py \
  --stage-repo "$STAGE_REPO" \
  --run-name "$RUN_NAME" \
  --upload-every "$UPLOAD_EVERY" \
  --poll-s 30 \
  -- --run-name "$RUN_NAME" "$@"
