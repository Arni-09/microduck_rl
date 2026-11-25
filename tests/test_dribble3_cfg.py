"""Dribble v3: turn-widened ball std, turn-range curriculum on top of v2."""
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_dribble_env_cfg import CMD_ANG_Z, TURN_STAGES


def test_dribble3_cfg():
    v2, v3 = load_env_cfg("Mjlab-Dribble2-Flat-MicroDuck"), load_env_cfg("Mjlab-Dribble3-Flat-MicroDuck")
    assert v3.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_turning
    assert v2.rewards["ball_proximity"].func is mdp.dribble_ball_proximity  # v2 untouched
    for k in ("track_linear_velocity", "track_angular_velocity_coarse"):  # v2 tracking kept
        assert v3.rewards[k].params == v2.rewards[k].params and v3.rewards[k].weight == v2.rewards[k].weight
    turns = [s["ang_vel_range"] for s in TURN_STAGES]
    assert turns == sorted(turns) and turns[0] > 0 and turns[-1] == CMD_ANG_Z[1]
    assert "turn_range" in v3.curriculum and "turn_range" not in load_env_cfg("Mjlab-Dribble3-Flat-MicroDuck", play=True).curriculum


def test_turning_widens_only_sideways(monkeypatch):
    err = torch.tensor([[0.13, 0.08], [0.13, 0.08], [0.21, 0.0], [0.21, 0.0]])  # ball pos (yaw frame)
    wz = torch.tensor([0.0, 0.6, 0.0, 0.6])
    monkeypatch.setattr(mdp, "dribble_ball_pos_yaw", lambda env, name: err)
    env = SimpleNamespace(device="cpu", command_manager=SimpleNamespace(
        get_command=lambda n: torch.stack([torch.zeros(4), torch.zeros(4), wz], 1)))
    r = mdp.dribble_ball_proximity_turning(env)
    old = mdp.dribble_ball_proximity(env)
    assert torch.allclose(r[0], old[0]) and torch.allclose(r[2], old[2])  # no turn → same as v1
    assert r[1] > 2 * r[0]                    # 8 cm sideways during a 0.6 turn is much cheaper
    assert torch.allclose(r[3], r[2])         # falling behind is not forgiven


def test_dribble4_5_cfg():
    v1, v2 = load_env_cfg("Mjlab-Dribble-Flat-MicroDuck"), load_env_cfg("Mjlab-Dribble2-Flat-MicroDuck")
    v4, v5 = load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck"), load_env_cfg("Mjlab-Dribble5-Flat-MicroDuck")
    # v4: v1's loose tracking (no strict terms) + following-gated proximity
    assert "track_linear_velocity_coarse" not in v4.rewards
    assert v4.rewards["track_linear_velocity"].params == v1.rewards["track_linear_velocity"].params
    assert v4.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_following
    # v5: v2 tracking + turning proximity
    assert v5.rewards["track_linear_velocity"].params == v2.rewards["track_linear_velocity"].params
    assert v5.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_turning
    for v in (v4, v5):
        assert "turn_range" in v.curriculum and v.rewards["ball_proximity"].weight > 0


def test_following_gate(monkeypatch):
    monkeypatch.setattr(mdp, "dribble_ball_pos_yaw", lambda env, name: torch.tensor([[0.13, 0.0]] * 3))
    cmd = torch.tensor([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.0, 0.4]])
    lin = torch.tensor([[0.2, 0.0], [0.0, 0.0], [0.2, 0.0]])   # follows / frozen / ignores turn
    ang = torch.zeros(3, 3)
    env = SimpleNamespace(device="cpu", command_manager=SimpleNamespace(get_command=lambda n: cmd),
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang))})
    r = mdp.dribble_ball_proximity_following(env)
    assert torch.isclose(r[0], torch.tensor(1.0))       # ball in place + following = full pay
    assert 0.3 < r[1] < 0.45 and 0.45 < r[2] < 0.6      # frozen / ignoring a turn pay less, not zero


def test_dribble6_and_continuation_pin():
    v6 = load_env_cfg("Mjlab-Dribble6-Flat-MicroDuck")
    assert v6.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_following
    assert "track_linear_velocity_coarse" in v6.rewards  # v2 tracking
    # resume (no MICRODUCK_WARM_START) must still see the inherited walk curricula at their final stage
    for name in ("Mjlab-Dribble4-Flat-MicroDuck", "Mjlab-Dribble5-Flat-MicroDuck", "Mjlab-Dribble6-Flat-MicroDuck"):
        for cname, term in load_env_cfg(name).curriculum.items():
            if cname == "turn_range":
                continue
            for val in term.params.values():
                if isinstance(val, list) and val and all(isinstance(v, dict) and "step" in v for v in val):
                    assert len(val) == 1 and val[0]["step"] == 0, (name, cname)


def test_dribble7_cfg():
    v2, v4, v7 = (load_env_cfg(f"Mjlab-Dribble{v}-Flat-MicroDuck") for v in (2, 4, 7))
    for k in ("track_linear_velocity", "track_angular_velocity", "track_linear_velocity_coarse"):
        assert v7.rewards[k].params == v2.rewards[k].params and v7.rewards[k].weight == v2.rewards[k].weight
    assert v7.rewards["ball_proximity"].func is v4.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_following
    assert v7.curriculum["turn_range"].params["velocity_stages"] == [{**TURN_STAGES[-1], "step": 0}]  # full ±0.6
    assert len(v4.curriculum["turn_range"].params["velocity_stages"]) == 4  # v4 untouched


def test_turn_tightgate(monkeypatch):
    v4, tg = load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck"), load_env_cfg("Mjlab-DribbleTurnTightGate-Flat-MicroDuck")
    assert tg.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_following
    assert v4.rewards["ball_proximity"].params.get("lin_std", 0.2) == 0.2  # dribble4 untouched
    assert "track_linear_velocity_coarse" not in tg.rewards  # no strict terms (that was dribble7)
    assert tg.curriculum["turn_range"].params["velocity_stages"] == [{**TURN_STAGES[-1], "step": 0}]
    monkeypatch.setattr(mdp, "dribble_ball_pos_yaw", lambda env, name: torch.tensor([[0.13, 0.0]] * 3))
    cmd = torch.tensor([[0.1, 0.0, 0.0], [0.2, 0.0, 0.4], [0.2, 0.0, 0.4]])
    lin = torch.tensor([[0.0, 0.0], [0.2, 0.0], [0.2, 0.0]])            # stands at 0.1 / ignores turn / follows
    ang = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.4]])
    env = SimpleNamespace(device="cpu", command_manager=SimpleNamespace(get_command=lambda n: cmd),
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang))})
    p = {k: v for k, v in tg.rewards["ball_proximity"].params.items() if k in ("lin_std", "ang_std")}
    r = mdp.dribble_ball_proximity_following(env, **p)
    assert 0.3 < r[0] < 0.45 and r[1] < 0.05 and torch.isclose(r[2], torch.tensor(1.0))
