"""Pass task: launch-speed solver, one-shot pass latch, and the cfg invariants the design rests on."""
import math
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_pass_env_cfg import HEAD_FREE_IT, PASS_STAGES, STEPS


def test_launch_speed_inverts_table():
    mu = torch.tensor([0.002, 0.004, 0.006, 0.0035])
    # Arrive 0 after exactly D(μ, v) metres → launch at v (table rows, and an interpolated μ between rows).
    d = torch.tensor([0.610, 0.336, 0.338, (0.207 + 0.124) / 2])
    v0 = mdp.pass_launch_speed(mu, d, torch.zeros(4))
    assert torch.allclose(v0[:3], torch.tensor([0.4, 0.6, 0.8]), atol=1e-3)
    assert 0.25 < v0[3] < 0.35
    # Arriving faster needs a faster launch; zero distance + arrive v → launch v.
    assert (mdp.pass_launch_speed(mu, d, torch.full((4,), 0.3)) > v0).all()
    assert torch.allclose(mdp.pass_launch_speed(mu, torch.zeros(4), torch.full((4,), 0.3)), torch.full((4,), 0.3), atol=1e-4)


def _env(ball_xy, ball_v, target):
    n = len(ball_xy)
    env = SimpleNamespace(num_envs=n, device="cpu", _pass_state={
        "target_w": torch.tensor(target), "armed": torch.zeros(n, dtype=torch.bool), "done": torch.zeros(n, dtype=torch.bool)})
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros(n, 3),
                                                 root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]] * n)))
    ball = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros(n, 3), root_link_lin_vel_w=torch.zeros(n, 3)))
    env.scene = {"robot": robot, "ball": ball}

    def put(xy, v):
        ball.data.root_link_pos_w[:, :2] = torch.tensor(xy)
        ball.data.root_link_lin_vel_w[:, :2] = torch.tensor(v)
    put(ball_xy, ball_v)
    return env, put


def test_pass_pays_once_after_receiving():
    # env 0: received then kicked along the target at 1 m/s; env 1: same but 90° off; env 2: never came close.
    env, put = _env([[0.1, 0.0], [0.1, 0.0], [0.5, 0.0]], [[0.0, 0.0]] * 3, [0.0, 0.0, 0.0])
    assert (mdp.pass_return(env) == 0).all()  # within reach: armed, nothing paid
    put([[0.4, 0.0], [0.0, 0.4], [0.6, 0.0]], [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    r = mdp.pass_return(env)
    assert abs(r[0] - 1.0) < 1e-6 and r[1] < 1e-3 and r[2] == 0
    put([[0.1, 0.0], [0.1, 0.0], [0.1, 0.0]], [[0.0, 0.0]] * 3)
    mdp.pass_return(env)  # come back and kick again: no second payout
    put([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0]], [[1.0, 0.0]] * 3)
    r = mdp.pass_return(env)
    assert r[0] == 0 and r[1] == 0 and abs(r[2] - 1.0) < 1e-6  # env 2 pays its (first) pass now


def test_pass_speed_and_direction_shape():
    env, put = _env([[0.1, 0.0]] * 4, [[0.0, 0.0]] * 4, [0.0, 0.0, 0.0, math.pi])
    mdp.pass_return(env)
    put([[0.4, 0.0]] * 4, [[0.5, 0.0], [3.0, 0.0], [math.cos(0.26), math.sin(0.26)], [1.0, 0.0]])
    r = mdp.pass_return(env, std_deg=15.0, speed=1.0)
    assert abs(r[0] - 0.5) < 1e-6 and abs(r[1] - 1.0) < 1e-6          # linear to 1 m/s, capped above
    assert abs(r[2] - math.exp(-1)) < 0.01 and r[3] < 1e-6             # 15° off → e⁻¹; away from the partner → 0


def test_cfg():
    cfg = load_env_cfg("Mjlab-Pass-Flat-MicroDuck")
    for gone in ("ball_proximity", "ball_velocity", "ball_visible"):
        assert gone not in cfg.rewards
    assert "ball_lost" not in cfg.terminations and "reset_ball" not in cfg.events
    ev = list(cfg.events)  # ball after robot reset + friction DR, perception after the ball
    assert ev.index("reset_base") < ev.index("ball_friction") < ev.index("reset_pass_ball") < ev.index("reset_dribble_perception")
    assert cfg.events["ball_friction"].params["ranges"][2] == (mdp.PASS_ROLL_MU[0], mdp.PASS_ROLL_MU[-1])
    dt = cfg.decimation * cfg.sim.mujoco.timestep
    assert abs(cfg.rewards["pass_return"].weight * dt - 20.0) < 1e-6
    for name in ("head_joint_vel", "action_rate_l2", "foot_slip"):  # cost-style terms: negative weights
        assert cfg.rewards[name].weight <= 0
    # Head pinned until HEAD_FREE_IT, then freed with the ball-centering reward on.
    st = cfg.curriculum["head_free_ball_centered"].params["weight_stages"]
    assert st[0]["weight"] == 0 and st[1]["weight"] > 0 and st[1]["step"] == HEAD_FREE_IT * STEPS
    assert cfg.curriculum["head_free_head_pose_tracking"].params["weight_stages"][1]["weight"] == 0
    assert cfg.events["reset_pass_ball"].params["bearing_deg"] == PASS_STAGES[0]["bearing_deg"]
    assert isinstance(cfg.commands["twist"], mdp.PassCommandCfg)
    # Obs slots unchanged in size: 61D actor contract.
    assert cfg.observations["actor"].terms["head_command"].func is mdp.dribble_ball_obs_truth
    assert cfg.observations["actor"].terms["body_command"].func is mdp.zero_command_padding
    # Mirror loss on, with the ball's y negated (same head-slot layout as dribble); head frees after the ±90° stage.
    from mjlab.tasks.registry import load_rl_cfg
    from mjlab_microduck.tasks.symmetry import DRIBBLE_SYMMETRY_CFG
    assert load_rl_cfg("Mjlab-Pass-Flat-MicroDuck").algorithm.symmetry_cfg == DRIBBLE_SYMMETRY_CFG
    assert HEAD_FREE_IT * STEPS > PASS_STAGES[-1]["step"]
