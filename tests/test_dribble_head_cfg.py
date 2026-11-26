"""Dribble with a free head on the GC2093: no head target, centred-ball reward, ball memory with age."""
import math
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp


def test_cfg():
    v4, h = load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck"), load_env_cfg("Mjlab-DribbleHead-Flat-MicroDuck")
    assert "head_pose_tracking" in v4.rewards
    assert not {"head_pose_tracking", "head_pose_bias"} & set(h.rewards) and "head_pose_bias_weight" not in h.curriculum
    assert h.rewards["ball_centered"].weight > 0 and h.rewards["head_joint_vel"].weight < 0  # cost fn returns ≥ 0
    assert h.rewards["ball_proximity"].func is v4.rewards["ball_proximity"].func  # follow gate kept
    assert h.observations["actor"].terms["head_command"].func is mdp.dribble_ball_obs_memory
    p = h.events["reset_dribble_perception"].params
    assert p["vfov_deg"][0] < 54.7 < p["vfov_deg"][1] and p["hfov_deg"][0] < 85.2 < p["hfov_deg"][1]
    assert h.curriculum["turn_range"].params["velocity_stages"][0]["ang_vel_range"] == 0.6


def _env(robot_xy, yaw, ball_xy, monkeypatch, seen):
    monkeypatch.setattr(mdp, "dribble_ball_in_camera_view", lambda env, name: torch.tensor([seen]))
    monkeypatch.setattr(mdp, "_yaw_rotate_into_robot", lambda env, v: torch.stack(
        (math.cos(yaw) * v[:, 0] + math.sin(yaw) * v[:, 1], -math.sin(yaw) * v[:, 0] + math.cos(yaw) * v[:, 1]), 1))
    ent = lambda xy: SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.tensor([[*xy, 0.0]])))
    return SimpleNamespace(device="cpu", num_envs=1, step_dt=0.02, scene={"robot": ent(robot_xy), "ball": ent(ball_xy)})


def test_memory_stays_in_world_and_ages(monkeypatch):
    env = _env((0.0, 0.0), 0.0, (0.13, 0.0), monkeypatch, True)
    o = mdp.dribble_ball_obs_memory(env, noise_abs=0, noise_rel=0, dropout_prob=0, odom_noise=0)
    assert torch.allclose(o, torch.tensor([[0.13, 0.0, 1.0, 0.0]]))
    # robot turns 90° left and the ball goes out of view: memory says "ball on my right", age grows
    env2 = _env((0.0, 0.0), math.pi / 2, (5.0, 5.0), monkeypatch, False)
    env2._dribble_perception = env._dribble_perception
    for _ in range(50):
        o = mdp.dribble_ball_obs_memory(env2, noise_abs=0, noise_rel=0, dropout_prob=0, odom_noise=0, max_age_s=2.0)
    assert torch.allclose(o[0, :2], torch.tensor([0.0, -0.13]), atol=1e-6)
    assert o[0, 2] == 0 and math.isclose(o[0, 3].item(), 0.15, rel_tol=1e-5)  # half of max age × 0.3
