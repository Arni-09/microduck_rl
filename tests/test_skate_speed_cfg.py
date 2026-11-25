"""Skate target-speed tasks: config invariants + the new wheel rewards on a live CPU env."""
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks import mdp
from mjlab.tasks.registry import load_env_cfg

TASKS = ("Mjlab-Velocity-SwizzleSpeed-MicroDuck", "Mjlab-Velocity-Stride2-MicroDuck", "Mjlab-Velocity-SwizzleSpeed2-MicroDuck")


@pytest.mark.parametrize("task", TASKS)
def test_speed_command_replaces_throttle(task):
    cfg = load_env_cfg(task)
    assert "wheel_speed" not in cfg.rewards and "braking" not in cfg.rewards
    assert cfg.rewards["wheel_roll_tracking"].weight > 0
    assert cfg.rewards["wheel_slip"].weight < 0  # wheel_slip_cost returns >= 0
    assert cfg.commands["twist"].ranges.lin_vel_x[0] == 0.0  # forward only
    assert cfg.commands["twist"].rel_standing_envs > 0
    assert cfg.curriculum["speed_range"].params["velocity_stages"][0]["step"] == 0


def test_stride2_gates_stride_rewards_on_rolling():
    r = load_env_cfg("Mjlab-Velocity-Stride2-MicroDuck").rewards
    for name in ("single_support", "skating_air_time", "glide"):
        assert r[name].params["rolling_gate"] is True and r[name].weight > 0
    assert r["glide"].params["stance_leg_only"] is True
    cfg = load_env_cfg("Mjlab-Velocity-Stride2-MicroDuck")
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert cfg.rewards["action_rate_l2"].weight == stages[0]["weight"]  # curriculum starts where the cfg does
    assert stages[-1]["weight"] == -2.0  # same end smoothness as the roller recipe


def test_speed2_strict_plus_coarse_and_small_steps():
    cfg = load_env_cfg("Mjlab-Velocity-SwizzleSpeed2-MicroDuck")
    fine, coarse = cfg.rewards["wheel_roll_tracking"], cfg.rewards["wheel_roll_tracking_coarse"]
    assert fine.params["std"] < coarse.params["std"] and fine.weight > 0 and coarse.weight > 0
    assert fine.func is coarse.func
    stages = cfg.curriculum["speed_range"].params["velocity_stages"]
    tops = [s["lin_vel_range"] for s in stages]
    assert tops[0] == 0.5 and max(b - a for a, b in zip(tops, tops[1:])) <= 0.1  # no big jumps
    assert cfg.commands["twist"].ranges.lin_vel_x == (0.0, tops[-1])
    # the speed1 task is unchanged (its run is on record)
    old = load_env_cfg("Mjlab-Velocity-SwizzleSpeed-MicroDuck").rewards["wheel_roll_tracking"]
    assert old.params["std"] == 0.25 and old.weight == 6.0


def test_wheel_rewards_on_live_env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg("Mjlab-Velocity-Stride2-MicroDuck")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset(seed=0)
    for _ in range(25):
        env.step(torch.zeros(4, env.action_manager.total_action_dim))
    s = "feet_ground_contact"
    track = mdp.wheel_roll_tracking_reward(env, "twist", s)
    slip = mdp.wheel_slip_cost(env, s)
    roll = mdp._stance_rolling(env, s)
    for x in (track, slip, roll):
        assert x.shape == (4,) and torch.isfinite(x).all()
    assert ((0 <= track) & (track <= 1)).all() and (slip >= 0).all() and ((0 <= roll) & (roll <= 1)).all()
    # standing still on the floor with still wheels: zero command pays fully, any speed command doesn't
    cmd = env.command_manager.get_command("twist")
    cmd[:, 0] = 0.0
    assert (mdp.wheel_roll_tracking_reward(env, "twist", s) > 0.9).all()
    cmd[:, 0] = 0.6
    assert (mdp.wheel_roll_tracking_reward(env, "twist", s) < 0.1).all()
    env.close()
