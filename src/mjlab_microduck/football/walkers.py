"""Pluggable low-level walkers for the football game.

A walker is the 50 Hz body policy every player runs: legacy 61D -> 14 actions
(the mouthless layout of the pre-2026-12 model; the game holds the mouth closed).
Observation layout, the same for every walker below (velocity-env actor terms):

    gyro (3) | projected gravity (3) | joint pos - HOME (14) | joint vel (14)
    | last action (14) | command (13) = twist (3), head pose (4), body pose (6)

Actions are joint-position offsets from HOME, scale 1.0 (velocity env:
`use_default_offset`, `scale: 1.0`; velstand's ONNX alike).

Two file formats load into the same torch module:
  - ONNX exported by scripts/export.py (normalizer baked in: Sub, Div, 4 Gemm + ELU);
  - an rsl_rl checkpoint (`actor_state_dict`: obs_normalizer + 61-512-256-128-14 ELU
    MLP); the normalizer is applied as rsl_rl does, (x - mean) / (std + 1e-2).

An optional GET-UP policy (same 61D layout, e.g. pollen-stand@9750 = the
Mjlab-StandUp task) takes over a robot while it leans more than `getup_on_deg`
and hands back below `getup_off_deg` (hysteresis), with a zero command block
(the stand-up task's idle command). velstand recovers from falls by itself.

Provenance (checked 2026-12-11, notebook "Football game imported"):
  velstand  Pollen's deployed walk+stand policy, Mjlab-VelStand-Rough-Backlash
            (j4i6yoq2@1250, Oct 2026): OLD robot model, 2 deg backlash, rough
            terrain, all-plastic gears.
  avgvx     walkspeed-avgvx-from-walk38250-s1@299 (Mjlab-WalkSpeedAvgVx-Flat,
            9 Dec 2026): OLD robot model (`walk` variant: sole collisions only),
            flat, no backlash, all-plastic gears, BAM delay 3-6 physics steps.
  pollen-stand@9750  Mjlab-StandUp-Flat: OLD robot model, all-plastic gears.
The game runs the NEW production model (robot_groundcontact.xml, 15 joints incl.
the mouth), no backlash, all-plastic gears for every robot: a model change for
every walker alike (the ladder skills held on the new model, notebook
"Football skills on the new production model"); production robots have metal
gears on 5 joints, which none of these walkers was trained with.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

OBS_DIM, ACT_DIM = 61, 14
CMD_SLICE = slice(48, 61)          # the 13D command block in the 61D obs
RSL_RL_NORM_EPS = 1e-2             # rsl_rl EmpiricalNormalization default


def repo_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(_REPO, p)


@dataclass(frozen=True)
class WalkerSpec:
    name: str
    walk: str                       # .onnx or rsl_rl .pt, repo-relative or absolute
    getup: str | None = None        # optional get-up policy (61D -> 14)
    getup_on_deg: float = 25.0      # trunk tilt that hands the robot to the get-up policy
    getup_off_deg: float = 10.0     # ... and back to the walker


WALKERS = {
    "velstand": WalkerSpec("velstand", "football/policies/velstand.onnx"),
    "avgvx": WalkerSpec("avgvx", "ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt",
                        getup="ckpts/pollen-stand/model_9750.pt"),
    "avgvx-nogetup": WalkerSpec("avgvx-nogetup", "ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt"),
}


def resolve_walker(spec) -> WalkerSpec:
    """A WalkerSpec, a registered name (WALKERS) or a policy file path."""
    if isinstance(spec, WalkerSpec):
        return spec
    if spec in WALKERS:
        return WALKERS[spec]
    return WalkerSpec(os.path.basename(spec), spec)


class MlpPolicy(torch.nn.Module):
    """obs normalizer + ELU MLP (61 -> 14), from an exported ONNX or an rsl_rl checkpoint."""

    def __init__(self, mean, div, layers):
        super().__init__()
        self.register_buffer("mean", mean.float().reshape(-1))
        self.register_buffer("div", div.float().reshape(-1))
        self.lin = torch.nn.ModuleList()
        for w, b in layers:
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w.float())
            lin.bias.data.copy_(b.float())
            self.lin.append(lin)
        assert self.lin[0].in_features == OBS_DIM and self.lin[-1].out_features == ACT_DIM, (
            f"expected a legacy {OBS_DIM}D -> {ACT_DIM} walker, got "
            f"{self.lin[0].in_features} -> {self.lin[-1].out_features}")

    @torch.no_grad()
    def forward(self, obs):
        x = (obs - self.mean) / self.div
        for i, lin in enumerate(self.lin):
            x = lin(x)
            if i < len(self.lin) - 1:
                x = torch.nn.functional.elu(x)
        return x

    @classmethod
    def from_onnx(cls, path):
        import onnx
        from onnx import numpy_helper
        m = onnx.load(path)
        W = {t.name: torch.as_tensor(numpy_helper.to_array(t).copy()) for t in m.graph.initializer}
        ops = [n.op_type for n in m.graph.node]
        assert ops == ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"], ops
        for n in m.graph.node:
            at = {a.name: a for a in n.attribute}
            if n.op_type == "Gemm":
                assert at["transB"].i == 1 and ("alpha" not in at or at["alpha"].f == 1.0)
            if n.op_type == "Elu":
                assert "alpha" not in at or at["alpha"].f == 1.0
        mean = W[m.graph.node[0].input[1]]
        div = W[m.graph.node[1].input[1]]
        layers = [(W[n.input[1]], W[n.input[2]]) for n in m.graph.node if n.op_type == "Gemm"]
        return cls(mean, div, layers)

    @classmethod
    def from_rsl_rl(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["actor_state_dict"]
        keys = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        layers = [(sd[f"mlp.{k}.weight"], sd[f"mlp.{k}.bias"]) for k in keys]
        mean = sd["obs_normalizer._mean"]
        div = sd["obs_normalizer._std"] + RSL_RL_NORM_EPS
        return cls(mean, div, layers)


def load_policy(path) -> MlpPolicy:
    path = repo_path(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"walker policy not found: {path}")
    return MlpPolicy.from_onnx(path) if path.endswith(".onnx") else MlpPolicy.from_rsl_rl(path)
