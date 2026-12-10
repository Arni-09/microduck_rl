#!/bin/sh
# Eval-only venv that simulates on the Apple GPU (Metal) instead of Warp's single-threaded CPU backend.
#   sh scripts/football/metal/setup.sh
#   .venv-metal/bin/python scripts/football/skill_exam.py <ckpt.pt> [...] <skill>      # ~5x faster, ~no CPU
# Same pins as uv.lock (mjlab 1.3.0, mujoco_warp 3.8.1, BAM, torch) except warp-lang 1.12 -> 1.17,
# which the community warp-metal overlay (github.com/innate-inc/warp-metal) needs; patch.py ports the
# small mjlab/mujoco_warp Metal patches (github.com/DavidDobas/mjlab@metal, mujoco_warp@metal-3.11).
# Not for training or HF Jobs: those stay on the main .venv / uv.lock.
# ponytail: re-run after uv.lock changes; drop once warp-metal + mjlab support Metal upstream.
set -e
cd "$(dirname "$0")/../.."
WHL=https://github.com/innate-inc/warp-metal/releases/download/v1.17.0.3/warp_metal-1.17.0.3-py3-none-macosx_11_0_arm64.whl
OV=$(mktemp); REQ=$(mktemp)
printf 'warp-lang==1.17.0\nprotobuf>=4.0,<7.0\nonnx>=1.20.1\nzmq ; python_version < "3.0"\n' > "$OV"
uv export --frozen --no-hashes --no-emit-project -q > "$REQ"
rm -rf .venv-metal && uv venv -q -p 3.12 .venv-metal
VIRTUAL_ENV=$PWD/.venv-metal uv pip install -q --overrides "$OV" -r "$REQ" "warp-metal @ $WHL"
VIRTUAL_ENV=$PWD/.venv-metal uv pip install -q --no-deps -e .
.venv-metal/bin/python scripts/football/metal/patch.py
.venv-metal/bin/python -c "import warp as wp; wp.init(); assert 'metal:0' in [str(d) for d in wp.get_devices()], 'no Metal device'; print('metal ok')" 2>&1 | tail -1
rm -f "$OV" "$REQ"
