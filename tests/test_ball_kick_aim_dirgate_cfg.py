"""BallKickAimWalkStartDirGate: B's task (BallKickAimWalkStart) with ONE reward change — the linear ball_lateral_speed
cost replaced by a Gaussian direction gate on the kick pay — plus the production-model handover bank (data swap)."""
import math
import os
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    AIM_BANK, AIM_BANK_NEWMODEL, AIM_DIR_FLOOR, AIM_DIR_STD_DEG,
)

B, D = "Mjlab-BallKickAimWalkStart-Flat-MicroDuck", "Mjlab-BallKickAimWalkStartDirGate-Flat-MicroDuck"
ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_cfg_differs_from_b_only_by_the_gate_and_the_bank():
    for play in (False, True):
        b, d = load_env_cfg(B, play=play), load_env_cfg(D, play=play)
        rb = {k: (r.func, r.weight, dict(r.params or {})) for k, r in b.rewards.items()}
        rd = {k: (r.func, r.weight, dict(r.params or {})) for k, r in d.rewards.items()}
        assert "ball_lateral_speed" in rb and "ball_lateral_speed" not in rd
        rb.pop("ball_lateral_speed")
        fb, fd = rb.pop("ball_forward_velocity"), rd.pop("ball_forward_velocity")
        assert rb == rd                                                    # every other reward identical
        assert fb[0] is mdp.ball_forward_velocity and fd[0] is mdp.ball_forward_velocity_aimed
        assert fd[1] == fb[1] > 0                                          # positive reward, same weight
        assert fd[2] == {**fb[2], "dir_std_deg": AIM_DIR_STD_DEG, "floor": AIM_DIR_FLOOR}
        assert list(b.events) == list(d.events)
        for k in b.events:
            pb, pd = dict(b.events[k].params or {}), dict(d.events[k].params or {})
            if k == "walk_start":
                assert pb["bank_path"] == AIM_BANK and pd["bank_path"] == AIM_BANK_NEWMODEL
                pb.pop("bank_path"), pd.pop("bank_path")
            assert b.events[k].func is d.events[k].func and pb.keys() == pd.keys(), k
        assert set(b.curriculum) == set(d.curriculum)
        for g in ("actor", "critic"):
            assert list(b.observations[g].terms) == list(d.observations[g].terms)
        assert d.observations["actor"].terms["head_command"].func is mdp.kick_aim_obs
        assert "mouth" in d.commands and "mouth_tracking" in d.rewards        # live mouth like every env
    assert load_rl_cfg(D).experiment_name not in (load_rl_cfg(B).experiment_name, "ball_kick_aim")


def test_new_bank_is_native_width():
    st = torch.load(os.path.join(ROOT, AIM_BANK_NEWMODEL))["states"]
    assert st.shape[1] == mdp.STATE_BANK_WIDTH and len(st) >= 500 and torch.isfinite(st).all()
    nj = layout.N_JOINTS
    assert 0.10 < st[:, 2 * nj].min() and st[:, 2 * nj].max() < 0.13


def _env(v_xy, aim_rad=0.0):
    n = len(v_xy)
    kd = torch.tensor([[math.cos(aim_rad), math.sin(aim_rad)]]).repeat(n, 1)
    v = torch.zeros(n, 3)
    v[:, :2] = torch.as_tensor(v_xy, dtype=torch.float)
    return SimpleNamespace(device="cpu", num_envs=n, scene={"ball": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_w=v))},
                           _ball_kick_dir_w=kd)


def test_gate_values():
    deg = torch.tensor([0.0, 5.0, 10.0, 15.0, -10.0, 90.0, 180.0])
    s = 1.35
    v = torch.stack([s * torch.cos(torch.deg2rad(deg)), s * torch.sin(torch.deg2rad(deg))], 1)
    r = mdp.ball_forward_velocity_aimed(_env(v), max_speed=1.0, dir_std_deg=12.0, floor=0.3)
    gate = 0.3 + 0.7 * torch.exp(-(deg / 12.0) ** 2)
    fwd = (s * torch.cos(torch.deg2rad(deg))).clamp(0.0, 1.0)
    assert torch.allclose(r, fwd * gate, atol=1e-6)
    assert torch.isclose(r[0], torch.tensor(1.0)) and torch.isclose(r[2], r[4])  # on target = old pay; symmetric
    assert r[5] == 0 and r[6] == 0                                                 # sideways / backwards: nothing
    assert (r >= 0).all()
    # direction is measured against the AIMED direction, not the heading
    aim = math.radians(15)
    r2 = mdp.ball_forward_velocity_aimed(_env([[math.cos(aim), math.sin(aim)], [1.0, 0.0]], aim_rad=aim))
    assert torch.isclose(r2[0], torch.tensor(1.0)) and r2[1] < 0.5
    # never NaN for a still ball
    assert mdp.ball_forward_velocity_aimed(_env([[0.0, 0.0]]))[0] == 0
