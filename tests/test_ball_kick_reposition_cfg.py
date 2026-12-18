"""BallKickReposition (card t_d6fe4a7c): a kick that may step / turn before kicking. Locks: what differs from
BallKickLaunchDirLaplace (and nothing else), signs, the gamma the pay undoes, the aim-offset curriculum, and the new
mdp semantics (aim drawn relative to the natural direction, kick latch needs a real strike, time factor, critic time)."""
import math
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    REPO_AIM_MAX_DEG, REPO_AIM_OFFSET_STAGES, REPO_BOX, REPO_CRITIC_TIME_SCALE, REPO_DEADLINE_S, REPO_FREE_S,
    REPO_GAMMA, REPO_KICK_MIN_SPEED, REPO_NATURAL_DIR, REPO_TAU_S,
)

LL, P = "Mjlab-BallKickLaunchDirLaplace-Flat-MicroDuck", "Mjlab-BallKickReposition-Flat-MicroDuck"
NEW_KICK_REACH = {"kick_min_speed", "natural_dir", "aim_max_deg", "full_box", "aim_offset_deg"}


def _terms(cfg):
    return {k: (r.func, r.weight, dict(r.params or {})) for k, r in cfg.rewards.items()}


def test_cfg_differs_from_dirlaplace_only_where_intended():
    for play in (False, True):
        a, b = load_env_cfg(LL, play=play), load_env_cfg(P, play=play)
        ta, tb = _terms(a), _terms(b)
        assert set(ta) == set(tb)
        for k in ta:
            if k != "kick_launch":
                assert ta[k] == tb[k], k                                  # every other reward identical
        f, w, p = tb["kick_launch"]
        assert f is mdp.kick_launch_pay and w > 0 and w == ta["kick_launch"][1]
        assert p == {**ta["kick_launch"][2], "free_s": REPO_FREE_S, "comp_gamma": REPO_GAMMA, "tau_s": REPO_TAU_S,
                     "deadline_s": REPO_DEADLINE_S}
        assert list(a.events) == list(b.events)
        pa, pb = a.events["kick_reach"].params, b.events["kick_reach"].params
        assert {k for k in pb if pa.get(k, None) != pb[k]} == NEW_KICK_REACH
        assert pb["kick_min_speed"] == REPO_KICK_MIN_SPEED and pb["full_box"] == REPO_BOX
        assert pb["aim_offset_deg"] == (REPO_AIM_OFFSET_STAGES[-1][1] if play else REPO_AIM_OFFSET_STAGES[0][1])
        # actor/critic obs untouched except live_aim=True on head_command (and critic time in body slot 3)
        for k, t in a.observations["actor"].terms.items():
            tb_ = b.observations["actor"].terms[k]
            exp_p = {**dict(t.params or {}), "live_aim": True} if k == "head_command" else dict(t.params or {})
            assert (t.func, exp_p, t.scale) == (tb_.func, dict(tb_.params or {}), tb_.scale), k
        assert list(a.observations["critic"].terms) == list(b.observations["critic"].terms)
        assert b.observations["critic"].terms["head_command"].params.get("live_aim") is True
        cb = b.observations["critic"].terms["body_command"]
        assert cb.func is mdp.kick_reach_cmd_obs and cb.params == {"time_scale": REPO_CRITIC_TIME_SCALE}
        assert set(b.curriculum) - set(a.curriculum) == ({"aim_offset"} if not play else set())
        assert set(a.curriculum) <= set(b.curriculum)
    st = load_env_cfg(P).curriculum["aim_offset"].params["param_stages"]
    offs = [s["params"]["aim_offset_deg"] for s in st]
    assert offs == sorted(offs) and offs[-1] >= 40.0 and [s["step"] for s in st] == [i * 24 for i, _ in REPO_AIM_OFFSET_STAGES]
    rl = load_rl_cfg(P)
    assert rl.experiment_name == "ball_kick_reposition" != load_rl_cfg(LL).experiment_name
    assert rl.algorithm.gamma == REPO_GAMMA                     # the pay undoes exactly the discount PPO applies


# ----------------------------------------------------------------- mdp terms on a fake env (robot at the origin, yaw 0)
class _Scene(dict):
    pass


def _fake(n=3):
    qpos, qvel = torch.zeros(n, 14), torch.zeros(n, 12)
    qpos[:, 3] = 1.0
    qpos[:, 10] = 1.0
    ball = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7, 14),
                                                    free_joint_v_adr=torch.arange(6, 12)),
                           data=SimpleNamespace(root_link_lin_vel_w=torch.zeros(n, 3)),
                           write_root_link_pose_to_sim=lambda *a: None,
                           write_root_link_velocity_to_sim=lambda *a: None)
    robot = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(0, 7)))
    scene = _Scene(ball=ball, robot=robot)
    scene.terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=0, step_dt=0.02,
                          episode_length_buf=torch.zeros(n, dtype=torch.long), scene=scene,
                          sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos, qvel=qvel)), _kick_aim=torch.zeros(n))
    kr = mdp._kick_reach_buffers(env)
    kr.vstar[:] = 1.0
    return env, kr


def _step(env, v_xy):
    env.common_step_counter += 1
    env.episode_length_buf += 1
    env.scene["ball"].data.root_link_lin_vel_w[:, :2] = torch.as_tensor(v_xy, dtype=torch.float)
    env.sim.data.qvel[:, 6:8] = torch.as_tensor(v_xy, dtype=torch.float)


def test_natural_dir_fit_and_clip():
    dy = torch.tensor([0.0, 0.04, 0.08, -0.06, 0.5, -0.5])
    deg = torch.rad2deg(mdp.kick_natural_dir(dy, *REPO_NATURAL_DIR))
    # launch@200 aim-0 stand rows: +0 / +18 / +35 / -14 deg -> the fit stays within 5 deg of each
    for d, want in zip(deg[:4], [0.2, 18.5, 35.3, -13.6]):
        assert abs(d - want) <= 5.0
    assert deg[4] == REPO_NATURAL_DIR[2] and deg[5] == -REPO_NATURAL_DIR[2]


def test_reset_draws_aim_relative_to_the_natural_direction():
    n = 4096
    env, kr = _fake(n)
    env._kr_banks = {"game": {"ball_rel": torch.zeros(1, 2), "ball_vel": torch.zeros(1, 2), "states": torch.zeros(1, 1)},
                     "walker": {"states": torch.zeros(1, 1)}}
    off = 30.0
    mdp.reset_kick_reach(env, torch.arange(n), game_bank="", walker_bank="", p_game=0.0, p_walker=0.0, reach=1.0,
                         full_box=REPO_BOX, aim_offset_deg=off, natural_dir=REPO_NATURAL_DIR,
                         aim_max_deg=REPO_AIM_MAX_DEG, kick_min_speed=REPO_KICK_MIN_SPEED)
    aim = env._kick_aim
    assert aim.abs().max() <= math.radians(REPO_AIM_MAX_DEG) + 1e-6
    assert kr.aim_offset.abs().max() <= math.radians(off) + 1e-5          # clip only ever pulls toward natural
    assert kr.aim_offset.abs().max() > math.radians(off) * 0.95           # the whole range is drawn
    assert kr.kick_min_speed == REPO_KICK_MIN_SPEED
    # kick direction = heading (yaw 0) rotated by the aim
    kd = mdp._ball_kick_dir(env)
    assert torch.allclose(torch.atan2(kd[:, 1], kd[:, 0]), aim, atol=1e-5)
    # without aim_offset_deg: the old uniform +-aim range (reach tasks unchanged)
    env2, kr2 = _fake(n)
    env2._kr_banks = env._kr_banks
    mdp.reset_kick_reach(env2, torch.arange(n), game_bank="", walker_bank="", p_game=0.0, p_walker=0.0, reach=1.0)
    assert env2._kick_aim.abs().max() <= math.radians(30.0) + 1e-6 and kr2.kick_min_speed == 0.0


def test_kick_latch_ignores_nudges_only_with_min_speed():
    env, kr = _fake()
    kr.kick_min_speed = REPO_KICK_MIN_SPEED
    _step(env, [[0.3, 0.0]] * 3)              # dribble nudge: 0 -> 0.3 m/s jump, slow ball
    mdp._kick_reach_update(env)
    assert not kr.touched.any()
    _step(env, [[1.0, 0.0]] * 3)              # strike
    mdp._kick_reach_update(env)
    assert kr.touched.all()
    env, kr = _fake()                          # default (reach / launch tasks): the nudge latches as before
    _step(env, [[0.3, 0.0]] * 3)
    mdp._kick_reach_update(env)
    assert kr.touched.all()


def _launch_pay_after_touch_at(touch_step, **kw):
    """Pay at the launch step for a straight 1.0 m/s kick along the aim (v* 1.0) struck at touch_step."""
    env, kr = _fake(1)
    for _ in range(touch_step - 1):
        _step(env, [[0.0, 0.0]])
        mdp.kick_launch_pay(env, **kw)
    for _ in range(round(mdp.KICK_LAUNCH_S / 0.02) + 1):
        _step(env, [[1.0, 0.0]])
        pay = mdp.kick_launch_pay(env, **kw)
    assert kr.launched.all() and torch.isclose(kr.t_kick, torch.tensor(touch_step * 0.02)).all()
    return float(pay[0])


def test_time_factor_undoes_the_discount_inside_the_free_window():
    kw = dict(dir_std_deg=20.0, dir_shape="laplace", floor=0.1, speed_scale=0.3)
    base = _launch_pay_after_touch_at(10, **kw)
    assert abs(base - 1.0) < 1e-5                                          # off by default = BallKickLaunch's pay
    comp = dict(kw, free_s=REPO_FREE_S, comp_gamma=REPO_GAMMA)
    # discounted to t = 0, a touch at 0.2 s and one at 0.9 s are worth the same (both inside the free window)
    p10, p45 = _launch_pay_after_touch_at(10, **comp), _launch_pay_after_touch_at(45, **comp)
    assert abs(REPO_GAMMA ** 10 * p10 - REPO_GAMMA ** 45 * p45) < 1e-4
    # past the free window the discount works again
    p50, p75 = _launch_pay_after_touch_at(50, **comp), _launch_pay_after_touch_at(75, **comp)
    assert abs(p50 - p75) < 1e-4 and REPO_GAMMA ** 75 * p75 < REPO_GAMMA ** 50 * p50
    # tau: mild explicit decay; deadline: nothing after it
    full = dict(comp, tau_s=REPO_TAU_S, deadline_s=REPO_DEADLINE_S)
    assert abs(_launch_pay_after_touch_at(45, **full) / p45 - math.exp(-0.9 / REPO_TAU_S)) < 1e-4
    assert _launch_pay_after_touch_at(round(REPO_DEADLINE_S / 0.02) + 2, **full) == 0.0


def test_time_counts_from_the_reset_not_the_random_first_episode_length():
    # train.py starts every env at a random episode_length_buf; the pay's clock must be time since the reset
    kw = dict(dir_std_deg=20.0, dir_shape="laplace", floor=0.1, speed_scale=0.3, free_s=REPO_FREE_S,
              comp_gamma=REPO_GAMMA, tau_s=REPO_TAU_S, deadline_s=REPO_DEADLINE_S)
    env, kr = _fake(1)
    env.episode_length_buf[:] = 200                                    # 4 s "into" the episode before any step
    for _ in range(9):
        _step(env, [[0.0, 0.0]])
        mdp.kick_launch_pay(env, **kw)
    for _ in range(round(mdp.KICK_LAUNCH_S / 0.02) + 1):
        _step(env, [[1.0, 0.0]])
        pay = mdp.kick_launch_pay(env, **kw)
    assert abs(float(pay[0]) - _launch_pay_after_touch_at(10, **kw)) < 1e-5 and float(pay[0]) > 0


def test_critic_time_slot_and_actor_slot_empty():
    env, kr = _fake(1)
    env.episode_length_buf[:] = 123
    for _ in range(50):
        _step(env, [[0.0, 0.0]])
        mdp._kick_reach_update(env)
    assert torch.isclose(mdp.kick_reach_cmd_obs(env, time_scale=REPO_CRITIC_TIME_SCALE)[0, 3],
                         torch.tensor(1.0 * REPO_CRITIC_TIME_SCALE))
    assert mdp.kick_reach_cmd_obs(env)[0, 3] == 0.0
    assert REPO_DEADLINE_S * REPO_CRITIC_TIME_SCALE <= 0.0101               # ~1 sd of the empty slot's 0.01 divisor


def test_option_layer_overrides_for_the_game_check():
    import pytest
    from mjlab_microduck.football.options import SkillCfg, skill_cfg_with
    c = skill_cfg_with(SkillCfg(), "kick2=ckpts/x.pt,kick2_gain=1.0,kick2_min_speed=0.45,kick2_notouch_s=2")
    assert c.kick2 == "ckpts/x.pt" and c.kick2_gain == 1.0 and c.kick2_min_speed == 0.45 and c.kick2_notouch_s == 2.0
    assert SkillCfg().kick2_min_speed == 0.0 and skill_cfg_with(SkillCfg(), None) == SkillCfg()   # default game unchanged
    assert SkillCfg().kick2_live_aim is False and skill_cfg_with(SkillCfg(), "kick2_live_aim=true").kick2_live_aim
    with pytest.raises(AttributeError):
        skill_cfg_with(SkillCfg(), "kick2_gian=1")


def test_live_aim_updates_with_robot_yaw_and_freezes_on_touch():
    def _set_yaw(env, yaws):
        for i, y in enumerate(yaws):
            env.sim.data.qpos[i, 3] = math.cos(y / 2.0)
            env.sim.data.qpos[i, 6] = math.sin(y / 2.0)

    env, kr = _fake(2)
    # env 0: target +30 deg, robot yaw 0 -> +30 deg; env 1: target +170 deg, robot yaw -170 deg -> -20 deg (wrap)
    t0, t1 = math.radians(30.0), math.radians(170.0)
    env._ball_kick_dir_w = torch.tensor([[math.cos(t0), math.sin(t0)], [math.cos(t1), math.sin(t1)]])
    env._kick_aim[:] = torch.tensor([t0, math.radians(-20.0)])
    _set_yaw(env, [0.0, math.radians(-170.0)])
    _step(env, [[0.0, 0.0], [0.0, 0.0]])
    o = mdp.kick_reach_ball_obs(env, aim_gain=0.2, live_aim=True)
    assert torch.allclose(o[:, 2], torch.tensor([math.radians(30.0), math.radians(-20.0)]) * 0.2, atol=1e-5)

    # turn env 0 left by +20 deg -> remaining aim +10 deg; env 1 right by -15 deg (to +175 deg) -> -5 deg
    _set_yaw(env, [math.radians(20.0), math.radians(175.0)])
    _step(env, [[0.0, 0.0], [0.0, 0.0]])
    o_live = mdp.kick_reach_ball_obs(env, aim_gain=0.2, live_aim=True)
    assert torch.allclose(o_live[:, 2], torch.tensor([math.radians(10.0), math.radians(-5.0)]) * 0.2, atol=1e-5)
    # default live_aim=False and held=True remain frozen at reset _kick_aim
    assert torch.allclose(mdp.kick_reach_ball_obs(env, aim_gain=0.2)[:, 2], env._kick_aim * 0.2, atol=1e-5)
    assert torch.allclose(mdp.kick_reach_ball_obs(env, aim_gain=0.2, held=True, live_aim=True)[:, 2],
                          env._kick_aim * 0.2, atol=1e-5)

    # strike on env 0 only: env 0 freezes at +10 deg on subsequent turns; env 1 keeps updating
    _step(env, [[1.0, 0.0], [0.0, 0.0]])
    mdp._kick_reach_update(env)
    assert kr.touched[0] and not kr.touched[1]
    _set_yaw(env, [math.radians(45.0), math.radians(160.0)])
    _step(env, [[1.0, 0.0], [0.0, 0.0]])
    o_post = mdp.kick_reach_ball_obs(env, aim_gain=0.2, live_aim=True)
    assert torch.isclose(o_post[0, 2], torch.tensor(math.radians(10.0) * 0.2), atol=1e-5)
    assert torch.isclose(o_post[1, 2], torch.tensor(math.radians(10.0) * 0.2), atol=1e-5)
