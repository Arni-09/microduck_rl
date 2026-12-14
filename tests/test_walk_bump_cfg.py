"""WalkBump (card t_946e6f8b): WalkSpeedAvgVx + robot-robot contact bumps."""
import math
import os
import types

import mujoco
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_walk_bump_env_cfg as B

AVG_VX = "Mjlab-WalkSpeedAvgVx-Flat-MicroDuck"
BUMP = "Mjlab-WalkBump-Flat-MicroDuck"
WALK_XML = os.path.join(os.path.dirname(mdp.__file__), "..", "robot", "microduck", "robot_walk.xml")


def test_only_the_bump_event_is_added():
    old, new = load_env_cfg(AVG_VX), load_env_cfg(BUMP)
    assert set(new.events) - set(old.events) == {"robot_bump"}
    assert set(old.events) <= set(new.events)
    assert new.events["push_robot"].params == old.events["push_robot"].params   # the velocity push stays
    assert set(new.rewards) == set(old.rewards)
    for name, term in old.rewards.items():
        assert new.rewards[name].weight == term.weight and new.rewards[name].params == term.params, name
    assert new.commands["twist"].ranges == old.commands["twist"].ranges
    assert list(new.observations["actor"].terms) == list(old.observations["actor"].terms)   # 65D layout


def test_bump_cfg_matches_the_game_measurement():
    t = load_env_cfg(BUMP).events["robot_bump"]
    assert t.mode == "step" and t.func is mdp.robot_bump
    p = t.params
    assert sum(w for _n, w in p["groups"]) == pytest.approx(1.0)
    assert 0 < p["dv_range"][0] < p["dv_range"][1] <= 1.0          # game impulse/mass p90 0.4-0.9 m/s
    assert 0.02 <= p["duration_s"][0] < p["duration_s"][1] <= 0.6   # game p90 0.2-0.6 s
    assert 10.0 <= p["max_force"] <= 25.0                            # game peak p90 9-21 N
    assert p["cooldown_s"][0] >= 0.5


def test_bump_bodies_exist_on_the_walk_model():
    m = mujoco.MjModel.from_xml_path(WALK_XML)
    names = {m.body(i).name for i in range(m.nbody)}
    for group, _w in B.BUMP_GROUPS:
        for n in group:
            assert n in names, n


class _Asset:
    def __init__(self, n_env, names):
        self.names = names
        self.indexing = types.SimpleNamespace(body_ids=torch.tensor([1]))
        self.wrench = torch.zeros(n_env, len(names), 3)

    def find_bodies(self, names, preserve_order=True):
        return [self.names.index(n) for n in names], list(names)

    def write_external_wrench_to_sim(self, forces, torques, env_ids=None, body_ids=None):
        for k, e in enumerate(env_ids.tolist()):
            for j, b in enumerate(body_ids):
                self.wrench[e, b] = forces[k, j]


def _fake_env(n_env, names):
    mj = types.SimpleNamespace(body_rootid=[0, 1, 1, 1, 1], body_subtreemass=[0.0, 0.8, 0.1, 0.1, 0.1])
    asset = _Asset(n_env, names)
    env = types.SimpleNamespace(num_envs=n_env, device="cpu", step_dt=0.02, scene={"robot": asset},
                                sim=types.SimpleNamespace(mj_model=mj))
    return env, asset


def test_robot_bump_pulses_are_horizontal_on_one_body_and_end():
    torch.manual_seed(0)
    names = ["trunk_base", "head", "ankle_left", "ankle_right"]
    groups = ((("head",), 0.5), (("ankle_left", "ankle_right"), 0.5))
    params = dict(groups=groups, dv_range=(0.4, 0.4), duration_s=(0.1, 0.1), cooldown_s=(1.0, 1.0),
                  max_force=20.0, asset_cfg=types.SimpleNamespace(name="robot"))
    env, asset = _fake_env(64, names)
    ev = mdp.robot_bump(types.SimpleNamespace(params=params), env)
    assert ev.mass == pytest.approx(0.8)
    ev(env, None, **params)                         # cooldown 0 at start: every env bumps now
    w = asset.wrench
    nz = (w.abs().sum(-1) > 0)
    assert (nz.sum(1) == 1).all()                   # exactly one body per env
    assert not nz[:, 0].any()                       # the trunk is not in the groups
    assert (w[..., 2] == 0).all()                   # horizontal
    mag = w.norm(dim=-1).sum(1)
    assert torch.allclose(mag, torch.full_like(mag, 0.8 * 0.4 / 0.1), atol=1e-4)   # F = m dv / d = 3.2 N
    for _ in range(5):                              # 0.1 s later the pulse is gone
        ev(env, None, **params)
    assert (asset.wrench.abs().sum() == 0)
    assert ev.n_bumps.min() == 1


def test_robot_bump_force_cap():
    names = ["head"]
    params = dict(groups=((("head",), 1.0),), dv_range=(1.0, 1.0), duration_s=(0.02, 0.02), cooldown_s=(1.0, 1.0),
                  max_force=20.0, asset_cfg=types.SimpleNamespace(name="robot"))
    env, asset = _fake_env(8, names)
    ev = mdp.robot_bump(types.SimpleNamespace(params=params), env)
    ev(env, None, **params)
    assert torch.allclose(asset.wrench.norm(dim=-1), torch.full((8, 1), 20.0))   # 0.8*1/0.02 = 40 N -> capped
    assert math.isclose(float(asset.wrench[..., 2].abs().max()), 0.0)
