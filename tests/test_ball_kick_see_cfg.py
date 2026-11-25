"""BallKickSee: ball estimate in the head slot, wider placement that never starts inside the toe."""
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import SEE_NOISE_STAGES, SEE_NOMINAL

T = "Mjlab-BallKickSee-Flat-MicroDuck"


def test_cfg():
    cfg, blind = load_env_cfg(T), load_env_cfg("Mjlab-BallKick-Flat-MicroDuck")
    assert cfg.observations["actor"].terms["head_command"].func is mdp.kick_ball_estimate_obs
    assert list(cfg.events).index("kick_ball_estimate") > list(cfg.events).index("reset_ball")
    assert {k: (r.func, r.weight) for k, r in cfg.rewards.items()} == {k: (r.func, r.weight) for k, r in blind.rewards.items()}
    widths = [n for _, n in SEE_NOISE_STAGES]
    assert widths == sorted(widths) and widths[-1] == (0.025, 0.04)
    assert SEE_NOMINAL[0] - widths[-1][0] - 0.035 > 0.034  # ball's rear surface stays ahead of the toe tip
    assert load_env_cfg(T, play=True).events["reset_ball"].params["noise_xy"] == widths[-1]
    assert load_rl_cfg(T).max_iterations == 1000


def test_estimate_is_offset_from_nominal(monkeypatch):
    n = 3
    qpos = torch.zeros(n, 14)
    qpos[:, 3] = 1.0                                   # robot at origin, yaw 0
    qpos[:, 7:9] = torch.tensor([[0.105, -0.042], [0.13, -0.042], [0.105, 0.0]])  # ball xy
    robot = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(0, 7)))
    ball = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7, 14)))
    env = SimpleNamespace(device="cpu", num_envs=n, scene={"robot": robot, "ball": ball},
                          sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)))
    mdp.kick_ball_estimate_reset(env, torch.arange(n), nominal=SEE_NOMINAL, noise_std=0.0)
    o = mdp.kick_ball_estimate_obs(env)
    assert torch.allclose(o[:, :2], torch.tensor([[0.0, 0.0], [0.025, 0.0], [0.0, 0.042]]), atol=1e-6)
    assert (o[:, 2:] == 0).all()
