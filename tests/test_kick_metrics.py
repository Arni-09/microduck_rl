"""Kick skill metrics (mdp.kick_launch_metrics): wired into the kick family, and READ-ONLY.

The bit-identity test builds the real BallKickReposition env on CPU twice (metrics on / off), steps both with the
same seeded actions and compares every reward term, the reward, the obs and the terminations step by step (~13 s;
checked to fail on a metric that draws one torch.rand).
"""
import pytest
import torch

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_ball_kick_env_cfg as K


@pytest.mark.parametrize("factory,buckets", [
    (K.make_microduck_ball_kick_reach_env_cfg, False),
    (K.make_microduck_ball_kick_launch_env_cfg, False),
    (K.make_microduck_ball_kick_launch_dir_laplace_env_cfg, False),
    (K.make_microduck_ball_kick_reposition_env_cfg, True),
])
def test_kick_tasks_register_the_metrics(factory, buckets):
    for play in (False, True):
        m = factory(play=play).metrics["kick_skill"]
        assert m.func is mdp.kick_launch_metrics and m.reduce == "last" and m.params == {"buckets": buckets}


class _Env:
    def __init__(self, n):
        self.num_envs, self.device, self.extras = n, "cpu", {}


def test_metrics_average_only_launched_episodes():
    from types import SimpleNamespace
    env = _Env(4)
    env._kick_dir = torch.tensor([[1.0, 0.0]] * 4)          # aim = +x for everyone
    deg = torch.deg2rad(torch.tensor([5.0, 25.0, 0.0, 35.0]))
    env._kr = SimpleNamespace(
        launched=torch.tensor([True, True, False, True]), touched=torch.tensor([True, True, True, False]),
        v_launch=torch.stack([torch.cos(deg), torch.sin(deg)], 1) * torch.tensor([[1.0], [0.6], [0.0], [1.2]]),
        t_kick=torch.tensor([0.4, 0.9, 0.3, 0.0]), vstar=torch.tensor([1.0, 1.2, 1.0, 0.6]),
        aim_offset=torch.deg2rad(torch.tensor([-5.0, 22.0, 1.0, 33.0])))
    term = mdp.kick_launch_metrics(SimpleNamespace(params={"buckets": True}), env)
    assert term(env, buckets=True).tolist() == [1.0, 1.0, 0.0, 1.0]
    term.reset(torch.tensor([0, 1, 2]))                     # env 3 keeps running
    log = env.extras["log"]
    assert log["Episode_Metrics/kick_launched"].tolist() == [1.0, 1.0, 0.0]
    assert log["Episode_Metrics/kick_touched"].tolist() == [1.0, 1.0, 1.0]
    assert torch.allclose(log["Episode_Metrics/kick_dir_err_deg"], torch.tensor([5.0, 25.0]), atol=1e-4)
    assert log["Episode_Metrics/kick_within10"].tolist() == [1.0, 0.0]          # env 2 (no launch) excluded
    assert torch.allclose(log["Episode_Metrics/kick_t_launch_s"], torch.tensor([0.4, 0.9]))
    assert torch.allclose(log["Episode_Metrics/kick_speed_ratio"], torch.tensor([1.0, 0.5]), atol=1e-5)
    assert log["Episode_Metrics/kick_within10_off00_10"].tolist() == [1.0]
    assert log["Episode_Metrics/kick_within10_off20_30"].tolist() == [0.0]
    assert log["Episode_Metrics/kick_within10_off30_40"].numel() == 0           # env 3 did not end
    # next step without a reset: the logger must not see these episodes again, but its stored dict keeps them
    term(env, buckets=True)
    assert env.extras["log"] is not log and all(env.extras["log"][k].numel() == 0 for k in term.keys)
    assert log["Episode_Metrics/kick_within10"].tolist() == [1.0, 0.0]


def _rollout(metrics_on: bool, steps: int):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils import random as random_utils
    random_utils.seed_rng(7)
    cfg = K.make_microduck_ball_kick_reposition_env_cfg(play=False)
    cfg.scene.num_envs = 8
    cfg.seed = 7
    if not metrics_on:
        del cfg.metrics["kick_skill"]
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    obs, _ = env.reset()
    g = torch.Generator().manual_seed(3)
    out, logs = [], []
    for _ in range(steps):
        a = torch.randn(8, env.action_manager.total_action_dim, generator=g) * 0.5
        obs, rew, term, trunc, extras = env.step(a)
        terms = torch.stack([env.reward_manager._step_reward[:, i].clone()
                             for i in range(len(env.reward_manager.active_terms))], 1)
        out.append((rew.clone(), terms, obs["actor"].clone(), obs["critic"].clone(), term.clone(), trunc.clone()))
        logs.append({k: v for k, v in extras.get("log", {}).items() if k.startswith("Episode_Metrics/kick")})
    env.close()
    return out, logs


def test_rewards_bit_identical_with_metrics_on_and_off():
    on, logs = _rollout(True, 120)
    off, _ = _rollout(False, 120)
    for t, (a, b) in enumerate(zip(on, off)):
        for x, y in zip(a, b):
            assert torch.equal(x, y), f"step {t} differs"
    assert any(l for l in logs) and all("Episode_Metrics/kick_skill" in l for l in logs if l)
