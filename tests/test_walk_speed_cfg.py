"""WalkSpeed tasks: the strict-instant one (failed run on record) and the averaged-forward-speed one."""
import math

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp

WALK = "Mjlab-Velocity-Flat-MicroDuck"
STRICT_INSTANT = "Mjlab-WalkSpeed-Flat-MicroDuck"
AVG_VX = "Mjlab-WalkSpeedAvgVx-Flat-MicroDuck"


def test_strict_instant_plus_loose_linear_tracking():
    old, new = load_env_cfg(WALK).rewards, load_env_cfg(STRICT_INSTANT).rewards
    fine, coarse = new["track_linear_velocity"], new["track_linear_velocity_coarse"]
    assert fine.func is coarse.func is old["track_linear_velocity"].func
    assert fine.params["std"] < coarse.params["std"] == old["track_linear_velocity"].params["std"]
    assert fine.weight > 0 and coarse.weight > 0
    assert abs(fine.weight + coarse.weight - old["track_linear_velocity"].weight) < 1e-9  # same reward mass
    stand_at_01 = fine.weight * math.exp(-(0.1 / fine.params["std"]) ** 2)
    assert stand_at_01 < 0.4 * fine.weight  # exp(-1) = 0.37


@pytest.mark.parametrize("task,added", [(STRICT_INSTANT, "track_linear_velocity_coarse"), (AVG_VX, "track_lin_vel_x_avg")])
def test_everything_else_is_the_walkers(task, added):
    old, new = load_env_cfg(WALK), load_env_cfg(task)
    assert set(new.rewards) - set(old.rewards) == {added}
    changed = {"track_linear_velocity"} if task == STRICT_INSTANT else set()
    for name, term in old.rewards.items():
        if name not in changed:
            assert new.rewards[name].weight == term.weight and new.rewards[name].params == term.params, name
    assert new.commands["twist"].ranges.lin_vel_x == old.commands["twist"].ranges.lin_vel_x
    assert new.commands["twist"].ranges.ang_vel_z == old.commands["twist"].ranges.ang_vel_z
    assert set(new.observations) == set(old.observations)  # 61D actor obs shared across the family


def test_avg_vx_term_cfg():
    cfg = load_env_cfg(AVG_VX)
    t = cfg.rewards["track_lin_vel_x_avg"]
    assert t.func is mdp.track_lin_vel_x_avg and t.weight > 0  # Gaussian in [0, 1] -> positive weight
    assert t.params["std"] <= 0.05 and 0.2 <= t.params["tau_s"] <= 1.0
    # the walker's instantaneous term is kept as is (loose gradient + lateral tracking)
    assert cfg.rewards["track_linear_velocity"].params["std"] == pytest.approx(math.sqrt(0.1))


def test_old_task_unchanged():
    r = load_env_cfg(WALK).rewards
    assert "track_linear_velocity_coarse" not in r and "track_lin_vel_x_avg" not in r
    assert r["track_linear_velocity"].weight == 2.0


class _FakeEnv:
    """Just enough env for track_lin_vel_x_avg: body-frame velocity, command, episode counter."""

    def __init__(self, n):
        self.step_dt = 0.02
        self.episode_length_buf = torch.full((n,), 10)
        self.vel = torch.zeros(n, 3)
        self.cmd = torch.zeros(n, 3)
        data = type("D", (), {})()
        data.root_link_lin_vel_b = self.vel
        self.scene = {"robot": type("A", (), {"data": data})()}
        cmd = self.cmd
        self.command_manager = type("C", (), {"get_command": lambda _s, _n: cmd})()


def test_avg_vx_ignores_swing_and_charges_shortfall():
    env = _FakeEnv(3)
    env.cmd[:, 0] = 0.1
    std, tau = 0.05, 0.5
    for t in range(500):  # 10 s
        phase = 2 * math.pi * 2.0 * t * env.step_dt  # 2 Hz stride
        env.vel[0, 0] = 0.1 + 0.04 * math.sin(phase)  # on speed, swinging ...
        env.vel[0, 1] = 0.17 * math.sin(phase)        # ... and swaying sideways (must be ignored)
        env.vel[1, 0] = 0.0                            # standing
        env.vel[2, 0] = 0.06 + 0.04 * math.sin(phase)  # 0.04 short
        r = mdp.track_lin_vel_x_avg(env, std=std, tau_s=tau)
    assert r[0] > 0.97  # swing and sway cost ~nothing
    assert r[1] < 0.03  # standing at asked 0.1 pays ~exp(-4)
    assert 0.4 < r[2] < 0.6  # 0.04 short ~ exp(-0.64) = 0.53
    env.episode_length_buf[:] = 1  # fresh episode: the EMA restarts at the current speed
    env.vel[1, 0] = 0.1
    assert mdp.track_lin_vel_x_avg(env, std=std, tau_s=tau)[1] > 0.99
