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
    # Unstick (opt-in, None = off = the original game): a get-up bout that lasts longer than
    # getup_max_s while the robot is NOT fallen (tilt < 60 deg) is a robot leaning on a board,
    # which pollen-stand (never saw a wall) can't fix. Hand it back to the walker for unstick_s,
    # during which the get-up only takes over again for a real fall; the walker meanwhile steps
    # away from the nearest board at backoff_speed (0 = it keeps the HL's command).
    getup_max_s: float | None = None
    unstick_s: float = 1.5
    backoff_speed: float = 0.3
    # Board guard (opt-in, None = off): within board_guard_m of a board (trunk centre), the part of
    # the walk command that points INTO that board is removed (the walker may still walk along it or
    # away). Board-stuck robots (11-12 Dec diagnosis) walked face-first into the 20 cm board and
    # hooked the head over it; leaning back 33 deg, neither pollen-stand nor the walker recovers.
    board_guard_m: float | None = None


_AVGVX = "ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt"
_POLLEN_STAND = "ckpts/pollen-stand/model_9750.pt"
WALKERS = {
    "velstand": WalkerSpec("velstand", "football/policies/velstand.onnx"),
    "avgvx": WalkerSpec("avgvx", _AVGVX, getup=_POLLEN_STAND),
    "avgvx-nogetup": WalkerSpec("avgvx-nogetup", _AVGVX),
    "avgvx-unstick": WalkerSpec("avgvx-unstick", _AVGVX, getup=_POLLEN_STAND, getup_max_s=2.0),
    "avgvx-unstick-nobackoff": WalkerSpec("avgvx-unstick-nobackoff", _AVGVX, getup=_POLLEN_STAND,
                                          getup_max_s=2.0, backoff_speed=0.0),
    # Board guard: sweep 0.07 / 0.10 / 0.15 m (getup_check.py, scripted vs scripted, seed 11): 0.10 keeps
    # goals (1.18 vs 0.98 without) and falls (0.50 vs 0.54) and cuts robots leaning at 120 s 21% -> 2.7%;
    # 0.15 blocks reaching balls at the boards (goals 0.75).
    "avgvx-guard": WalkerSpec("avgvx-guard", _AVGVX, getup=_POLLEN_STAND, board_guard_m=0.10),
}


def resolve_walker(spec) -> WalkerSpec:
    """A WalkerSpec, a registered name (WALKERS) or a policy file path; `name@key=value,...` overrides
    WalkerSpec fields of a registered name (e.g. `avgvx-guard@board_guard_m=0.1`)."""
    if isinstance(spec, WalkerSpec):
        return spec
    if "@" in spec:
        import dataclasses
        name, over = spec.split("@", 1)
        base = WALKERS[name]
        kw = {}
        for kv in over.split(","):
            k, v = kv.split("=")
            if v.lower() == "none":
                kw[k] = None
            else:
                try:
                    kw[k] = float(v)
                except ValueError:          # a path (walk=..., getup=...)
                    kw[k] = v
        return dataclasses.replace(base, name=spec, **kw)
    if spec in WALKERS:
        return WALKERS[spec]
    return WalkerSpec(os.path.basename(spec), spec)


class MlpPolicy(torch.nn.Module):
    """obs normalizer + ELU MLP, from an exported ONNX or an rsl_rl checkpoint.

    Every caller feeds the legacy 61D obs and reads 14 actions. A mouth-aware network (65 -> 15,
    layout.py, every policy trained on the 2026-12 model) is run behind an adapter, the way the
    daemon runs it with the mouth owned by the robot (layout.DEFAULT_MOUTH_OWNER): the game holds
    the mouth servo closed (-5 deg, physics.py), so the network sees mouth position = the target,
    velocity 0, last action = the target, mouth command = closed, and its mouth action is dropped.
    (Constants, not the measured mouth state: the held servo stays within ~1 deg of its target.)"""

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
        from mjlab_microduck import layout as L
        io = (self.lin[0].in_features, self.lin[-1].out_features)
        assert io in ((OBS_DIM, ACT_DIM), (L.OBS_LEN, L.ACTION_LEN)), (
            f"expected a legacy {OBS_DIM}D -> {ACT_DIM} or a {L.OBS_LEN}D -> {L.ACTION_LEN} walker, got {io}")
        self.mouth_aware = io == (L.OBS_LEN, L.ACTION_LEN)
        if self.mouth_aware:
            m = L.MOUTH_CLOSED - L.MOUTH_HOME
            base = torch.zeros(L.OBS_LEN)
            base[L.OBS["joint_pos"][0] + L.MOUTH] = m
            base[L.OBS["last_action"][0] + L.MOUTH] = m
            base[L.OBS["mouth"][0]] = m
            self.register_buffer("obs_base", base)
            self.register_buffer("obs_idx", torch.as_tensor(L.legacy_obs_index(), dtype=torch.long))
            self.register_buffer("act_idx", torch.as_tensor(L.legacy_action_index(), dtype=torch.long))

    @torch.no_grad()
    def forward(self, obs):
        if self.mouth_aware:
            full = self.obs_base.expand(obs.shape[:-1] + self.obs_base.shape).clone()
            full[..., self.obs_idx] = obs
            obs = full
        x = (obs - self.mean) / self.div
        for i, lin in enumerate(self.lin):
            x = lin(x)
            if i < len(self.lin) - 1:
                x = torch.nn.functional.elu(x)
        return x[..., self.act_idx] if self.mouth_aware else x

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
