#!/usr/bin/env python3
"""Remote bootstrap executed inside a Colab VM by `colab run`.

Downloads the latest source tarball from the private HF dataset repo (or clones git),
installs an isolated Python 3.12 environment via pinned uv 0.11.30, and delegates to
`scripts/football/game/hf_train_hier.py run` (which stages skill checkpoints and
periodically uploads model_*.pt + log.csv to Arni09/microduck-football-stage).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

WORK = "/content/microduck_rl"


def run(cmd, **kw):
    print(f"[colab] $ {cmd if isinstance(cmd, str) else ' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, **kw)


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit("usage: _colab_bootstrap.py <hf_train_hier run args...>")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("error: HF_TOKEN env var is required inside Colab")
    os.environ["HF_TOKEN"] = token

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[colab] GPU: {gpu}", flush=True)
    if "T4" in gpu:
        print("[colab] WARNING: T4 is very slow for 4096-world MuJoCo Warp; prefer L4 or A100.", flush=True)

    source_mode = os.environ.get("COLAB_SOURCE_MODE", "hf_tarball")
    namespace = os.environ.get("COLAB_NAMESPACE", "Arni09")
    git_url = os.environ.get("COLAB_GIT_URL", "https://github.com/Arni-09/microduck_rl.git")
    git_branch = os.environ.get("COLAB_GIT_BRANCH", "feat/football-game")

    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK, exist_ok=True)

    if source_mode == "hf_tarball":
        run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.27.0"])
        from huggingface_hub import hf_hub_download

        tar = hf_hub_download(f"{namespace}/mjlab-microduck-src", "src-latest.tar.gz", repo_type="dataset")
        run(["tar", "-xzf", tar, "-C", WORK])
    elif source_mode == "git":
        run(["git", "clone", "--depth", "1", "-b", git_branch, git_url, WORK])
    else:
        raise SystemExit(f"error: unknown COLAB_SOURCE_MODE={source_mode!r}")

    if not os.path.exists("/root/.local/bin/uv"):
        run("curl -LsSf https://astral.sh/uv/0.11.30/install.sh | sh", shell=True)
    os.environ["PATH"] = "/root/.local/bin:" + os.environ["PATH"]
    os.environ["UV_LINK_MODE"] = "copy"
    os.environ.pop("PYTHONPATH", None)

    os.chdir(WORK)
    run(["uv", "sync", "--no-progress"])

    cmd = ["uv", "run", "python", "scripts/football/game/hf_train_hier.py", "run", *args]
    run(cmd)


if __name__ == "__main__":
    main()
