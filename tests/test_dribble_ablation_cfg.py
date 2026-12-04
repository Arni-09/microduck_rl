"""DribbleDir ablations: each arm differs from DribbleDir v2 only where intended."""
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp


def test_rate_arm_matches_dir_except_command():
    d, r = load_env_cfg("Mjlab-DribbleDir-Flat-MicroDuck"), load_env_cfg("Mjlab-DribbleRate-Flat-MicroDuck")
    assert not isinstance(r.commands["twist"], mdp.BallDirectionCommandCfg)
    assert r.commands["twist"].resampling_time_range == d.commands["twist"].resampling_time_range
    assert r.commands["twist"].ranges.lin_vel_x == d.commands["twist"].ranges.lin_vel_x
    assert r.terminations["ball_lost"].params == d.terminations["ball_lost"].params
    assert set(r.rewards) == set(d.rewards)
    for k in d.rewards:
        if k != "ball_velocity":
            assert r.rewards[k].func is d.rewards[k].func and r.rewards[k].weight == d.rewards[k].weight, k
    assert r.rewards["ball_velocity"].func is mdp.dribble_ball_velocity_tracking  # yaw frame = own heading
    st = r.curriculum["turn_range"].params
    assert st["lin_vel_min"] == 0.1 and st["velocity_stages"][-1]["ang_vel_range"] == d.commands["twist"].heading_clip


def test_slot_arm_one_change():
    d, s = load_env_cfg("Mjlab-DribbleDir-Flat-MicroDuck"), load_env_cfg("Mjlab-DribbleDirSlot-Flat-MicroDuck")
    assert s.rewards["ball_velocity"].func is mdp.dribble_ball_velocity_tracking
    assert d.rewards["ball_velocity"].func is mdp.dribble_ball_direction_velocity
    assert s.commands["twist"] == d.commands["twist"]


def test_curriculum_speed_floor():
    cfg = SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=None, lin_vel_y=(-0.1, 0.1), ang_vel_z=None))
    env = SimpleNamespace(common_step_counter=10, command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(cfg=cfg)))
    stages = [{"step": 0, "lin_vel_range": 0.3, "ang_vel_range": 0.6}, {"step": 100, "lin_vel_range": 0.3, "ang_vel_range": 1.0}]
    mdp.velocity_command_ranges_curriculum(env, None, "twist", stages, update_lin_vel_y=False, forward_only=True, lin_vel_min=0.1)
    assert cfg.ranges.lin_vel_x == (0.1, 0.3) and cfg.ranges.ang_vel_z == (-0.6, 0.6) and cfg.ranges.lin_vel_y == (-0.1, 0.1)
    mdp.velocity_command_ranges_curriculum(env, None, "twist", stages, update_lin_vel_y=False, forward_only=True)
    assert cfg.ranges.lin_vel_x == (0.0, 0.3)  # default unchanged
