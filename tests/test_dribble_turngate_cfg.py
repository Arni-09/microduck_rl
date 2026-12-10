"""Turn-gate (task id Dribble4): following-gated ball proximity, turn-widened sideways std, turn curriculum."""
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_dribble_env_cfg import CMD_ANG_Z, TURN_STAGES_FAST


def test_turngate_cfg():
    v1, v4 = load_env_cfg("Mjlab-Dribble-Flat-MicroDuck"), load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck")
    # v1's loose tracking (no strict terms) + following-gated proximity
    assert "track_linear_velocity_coarse" not in v4.rewards
    assert v4.rewards["track_linear_velocity"].params == v1.rewards["track_linear_velocity"].params
    assert v4.rewards["ball_proximity"].func is mdp.dribble_ball_proximity_following
    assert v4.rewards["ball_proximity"].weight > 0
    turns = [s["ang_vel_range"] for s in TURN_STAGES_FAST]
    assert turns == sorted(turns) and turns[0] > 0 and turns[-1] == CMD_ANG_Z[1]
    assert v4.curriculum["turn_range"].params["velocity_stages"] == TURN_STAGES_FAST
    assert "turn_range" not in load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck", play=True).curriculum


def test_continuation_pins_inherited_curricula():
    # resume (no MICRODUCK_WARM_START) must still see the inherited walk curricula at their final stage
    for cname, term in load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck").curriculum.items():
        if cname == "turn_range":
            continue
        for val in term.params.values():
            if isinstance(val, list) and val and all(isinstance(v, dict) and "step" in v for v in val):
                assert len(val) == 1 and val[0]["step"] == 0, cname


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
