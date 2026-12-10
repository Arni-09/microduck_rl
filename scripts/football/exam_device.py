"""EXAM_DEVICE: where the football exams and the rally simulate.

  EXAM_DEVICE=cpu    (default) Warp CPU, exactly as every baseline so far
  EXAM_DEVICE=cuda   GPU0 only (nvidia-smi index 0; `gpu` / `cuda:0` are aliases)

Import this module BEFORE anything initialises CUDA (mjlab / warp / torch.cuda): on cuda it pins the process to
GPU0 (CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=0, unless already set), so cuda:0 is never another GPU.
Then call use_exam_device() in the process that builds the env: on cuda it also makes cuda:0 torch's default
device, so the scripts' own torch.zeros(N) / torch.rand(...) land next to the env tensors without per-line edits.
CPU and GPU physics differ numerically, so results agree statistically, not per step.
"""
import os

_ALIASES = {"cpu": "cpu", "cuda": "cuda:0", "cuda:0": "cuda:0", "gpu": "cuda:0"}
_name = os.environ.get("EXAM_DEVICE", "cpu").strip().lower() or "cpu"
if _name not in _ALIASES:
    raise SystemExit(f"EXAM_DEVICE={_name!r}: use cpu or cuda (GPU0 only)")
DEV = _ALIASES[_name]
if DEV != "cpu":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def use_exam_device() -> str:
    """Make DEV torch's default device in this process (no-op on cpu) and return it."""
    if DEV != "cpu":
        import torch

        torch.set_default_device(DEV)
        print(f"EXAM_DEVICE={_name}: simulating on {DEV} ({torch.cuda.get_device_name(0)}, "
              f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']})", flush=True)
    return DEV
