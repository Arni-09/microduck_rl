"""Get a run's checkpoint from the HF Hub into ckpts/<run>/model_<N>.pt and print its path.

  uv run scripts/football/ckpt.py <run>            # latest checkpoint, e.g. swizzle-seed1-c2
  uv run scripts/football/ckpt.py <run> <N>        # a specific iteration (nearest saved one if not exact)
  uv run scripts/football/ckpt.py <run> --list     # iterations available on the Hub

<run> = the HF repo name under equilibre-laboratories (the "Runs" box on the tracker).
Already in ckpts/? Nothing is downloaded.
"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

NS = "equilibre-laboratories"
CKPTS = Path(__file__).resolve().parents[2] / "ckpts"


def fetch(run: str, it: int | None = None) -> Path:
    if it is not None and (local := CKPTS / run / f"model_{it}.pt").exists():
        return local
    files = {int(Path(f).stem.split("_")[1]): f for f in list_repo_files(f"{NS}/{run}")
             if Path(f).name.startswith("model_") and f.endswith(".pt") and "/init/" not in f}
    n = max(files) if it is None else min(files, key=lambda k: abs(k - it))
    dst = CKPTS / run / f"model_{n}.pt"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(f"{NS}/{run}", files[n]), dst)
    return dst


if __name__ == "__main__":
    run, *rest = sys.argv[1:]
    if rest == ["--list"]:
        print(" ".join(sorted((Path(f).stem.split("_")[1] for f in list_repo_files(f"{NS}/{run}")
                               if Path(f).name.startswith("model_") and "/init/" not in f), key=int)))
    else:
        print(fetch(run, int(rest[0]) if rest else None).relative_to(Path.cwd(), walk_up=True))
