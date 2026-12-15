"""BallKickReach (card t_91337096): kick B's dirgate task with game kick starts, a live ball estimate, the target-speed
input and the kick pay windowed after the touch. Locks: what differs from the dirgate task (and nothing else), signs,
the curriculum, the game bank, and the touch latch / window / obs freeze semantics of the new mdp terms."""
import math
import os
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    AIM_DIR_FLOOR, AIM_DIR_STD_DEG, KICK_WINDOW_S, REACH_BOX, REACH_GAME_BANK, REACH_STAGES, VSTAR_RANGE,
)

D, R = "Mjlab-BallKickAimWalkStartDirGate-Flat-MicroDuck", "Mjlab-BallKickReach-Flat-MicroDuck"
ROOT = os.path.join(os.path.dirname(__file__), "..")
REPLACED_EVENTS = {"walk_start", "reset_ball", "kick_ball_estimate", "kick_aim"}


def _terms(cfg):
    return {k: (r.func, r.weight, dict(r.params or {})) for k, r in cfg.rewards.items()}


def test_cfg_differs_from_dirgate_only_where_intended():
    for play in (False, True):
        d, r = load_env_cfg(D, play=play), load_env_cfg(R, play=play)
        td, tr = _terms(d), _terms(r)
        assert set(td) - set(tr) == {"ball_forward_velocity", "ball_speed_overshoot"}
        assert set(tr) - set(td) == {"kick_pay", "kick_overshoot"}
        for k in set(td) & set(tr):
            assert td[k] == tr[k], k                                          # every other reward identical
        f, w, p = tr["kick_pay"]
        assert f is mdp.kick_reach_pay and w > 0 and p == {"dir_std_deg": AIM_DIR_STD_DEG, "floor": AIM_DIR_FLOOR,
                                                           "window_s": KICK_WINDOW_S}
        f, w, p = tr["kick_overshoot"]
        assert f is mdp.kick_reach_overshoot and w < 0 and p["window_s"] == KICK_WINDOW_S
        assert -w < tr["kick_pay"][1]                                       # erring hard stays cheaper than no kick
        # events: the four BallKickAim reset terms -> one kick_reach right after set_ground_state, rest in order
        ed, er = list(d.events), list(r.events)
        assert [k for k in ed if k not in REPLACED_EVENTS] == [k for k in er if k != "kick_reach"]
        assert er[er.index("set_ground_state") + 1] == "kick_reach"
        kp = r.events["kick_reach"].params
        assert kp["walker_bank"] == d.events["walk_start"].params["bank_path"] and kp["game_bank"] == REACH_GAME_BANK
        assert kp["full_box"] == REACH_BOX and kp["vstar_range"] == VSTAR_RANGE
        assert kp["reach"] == (1.0 if play else REACH_STAGES[0][1])
        for g in ("actor", "critic"):
            assert list(d.observations[g].terms) == list(r.observations[g].terms)
            assert r.observations[g].terms["head_command"].func is mdp.kick_reach_ball_obs
            assert r.observations[g].terms["body_command"].func is mdp.kick_reach_cmd_obs
            assert r.observations[g].terms["head_command"].scale == d.observations[g].terms["head_command"].scale
        assert ("reach" in r.curriculum) == (not play)
        assert set(r.curriculum) - {"reach"} == set(d.curriculum)
        assert "mouth" in r.commands and "mouth_tracking" in r.rewards
    st = load_env_cfg(R).curriculum["reach"].params["param_stages"]
    assert [s["params"]["reach"] for s in st] == sorted(s["params"]["reach"] for s in st) and st[-1]["params"]["reach"] == 1.0
    assert load_rl_cfg(R).experiment_name == "ball_kick_reach" != load_rl_cfg(D).experiment_name


def test_game_bank():
    b = torch.load(os.path.join(ROOT, REACH_GAME_BANK))
    st, br = b["states"], b["ball_rel"]
    assert st.shape[1] == mdp.STATE_BANK_WIDTH and len(st) >= 4096 and torch.isfinite(st).all()
    assert br.shape == (len(st), 2) and b["ball_vel"].shape == (len(st), 2)
    assert (br[:, 0] >= 0.05).all() and (br[:, 0] <= 0.30).all() and (br[:, 1].abs() <= 0.13).all()
    nj = mdp._layout.N_JOINTS
    assert 0.09 < st[:, 2 * nj].min() and st[:, 2 * nj].max() < 0.15                # trunk z of an upright robot


# ---------------------------------------------------------------- mdp terms on a fake env (robot at the origin, yaw 0)
def _fake(n=3):
    qpos, qvel = torch.zeros(n, 14), torch.zeros(n, 12)
    qpos[:, 3] = 1.0
    qpos[:, 10] = 1.0
    ball = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7, 14),
                                                    free_joint_v_adr=torch.arange(6, 12)),
                           data=SimpleNamespace(root_link_lin_vel_w=torch.zeros(n, 3)))
    robot = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(0, 7)))
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=0, step_dt=0.02,
                          episode_length_buf=torch.zeros(n, dtype=torch.long), scene={"ball": ball, "robot": robot},
                          sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos, qvel=qvel)), _kick_aim=torch.zeros(n))
    kr = mdp._kick_reach_buffers(env)
    kr.vstar[:] = torch.tensor([1.0, 0.6, 1.4])[:n]
    return env, kr


def _step(env, v_xy, ball_xy=None):
    env.common_step_counter += 1
    env.episode_length_buf += 1
    env.scene["ball"].data.root_link_lin_vel_w[:, :2] = torch.as_tensor(v_xy, dtype=torch.float)
    env.sim.data.qvel[:, 6:8] = torch.as_tensor(v_xy, dtype=torch.float)
    if ball_xy is not None:
        env.sim.data.qpos[:, 7:9] = torch.as_tensor(ball_xy, dtype=torch.float)


def test_touch_latch_window_and_speed_normalisation():
    env, kr = _fake()
    # a ball rolling along the aim before any strike pays nothing
    _step(env, [[0.1, 0.0]] * 3)
    assert (mdp.kick_reach_pay(env) == 0).all()
    assert not kr.touched.any()                                                  # 0 -> 0.1 is below the 0.15 jump
    _step(env, [[0.12, 0.0]] * 3)
    assert not kr.touched.any() and (mdp.kick_reach_pay(env) == 0).all()
    # strike: 1.0 m/s straight along the aim
    _step(env, [[1.0, 0.0]] * 3)
    pay, over = mdp.kick_reach_pay(env), mdp.kick_reach_overshoot(env)
    assert kr.touched.all()
    assert torch.allclose(pay, torch.tensor([1.0, 1.0, 1.0 / 1.4]), atol=1e-5)   # min(v / v*, 1)
    assert torch.allclose(over, torch.tensor([0.0, (1.0 - 0.6) / 0.6, 0.0]), atol=1e-5)
    # same step again (another term): cached, no double update
    assert torch.equal(mdp.kick_reach_pay(env), pay)
    # pays until window_s after the touch, then nothing
    t_touch = kr.t_touch.clone()
    for _ in range(int(KICK_WINDOW_S / 0.02)):
        _step(env, [[1.0, 0.0]] * 3)
    assert (mdp.kick_reach_pay(env) > 0).all()
    _step(env, [[1.0, 0.0]] * 3)
    assert (mdp.kick_reach_pay(env) == 0).all() and (mdp.kick_reach_overshoot(env) == 0).all()
    assert torch.equal(kr.t_touch, t_touch)                                      # latched once


def test_direction_gate_matches_dirgate():
    env, kr = _fake()
    deg = torch.tensor([0.0, 10.0, 30.0])
    s = 2.0
    _step(env, torch.stack([s * torch.cos(torch.deg2rad(deg)), s * torch.sin(torch.deg2rad(deg))], 1))
    gate = AIM_DIR_FLOOR + (1 - AIM_DIR_FLOOR) * torch.exp(-(deg / AIM_DIR_STD_DEG) ** 2)
    fwd = s * torch.cos(torch.deg2rad(deg))
    assert torch.allclose(mdp.kick_reach_pay(env), (fwd / kr.vstar).clamp(max=1) * gate, atol=1e-5)


def test_ball_estimate_live_then_frozen_at_touch():
    env, kr = _fake(1)
    _step(env, [[0.0, 0.0]], ball_xy=[[0.20, 0.05]])
    o = mdp.kick_reach_ball_obs(env)
    assert torch.allclose(o[0, :2], torch.tensor([0.20 - 0.105, 0.05 + 0.042]), atol=1e-6)
    _step(env, [[0.1, 0.0]], ball_xy=[[0.15, 0.0]])                              # rolls in, no strike yet
    o = mdp.kick_reach_ball_obs(env)
    c = mdp.kick_reach_cmd_obs(env)
    assert torch.allclose(o[0, :2], torch.tensor([0.15 - 0.105, 0.042]), atol=1e-6)
    assert torch.isclose(c[0, 0], torch.tensor(0.1 * 0.033)) and torch.isclose(c[0, 2], torch.tensor(0.0))
    _step(env, [[1.3, 0.2]], ball_xy=[[0.2, 0.01]])                              # struck: obs keeps the last pre-touch
    assert torch.allclose(mdp.kick_reach_ball_obs(env)[0, :2], o[0, :2])
    assert kr.touched.all()
    assert torch.allclose(mdp.kick_reach_cmd_obs(env)[0, :2], c[0, :2])
    # the target-speed input stays inside about ±1 sd of an empty slot (divisor 0.01) over VSTAR_RANGE
    for vs in VSTAR_RANGE:
        kr.vstar[:] = vs
        assert abs(mdp.kick_reach_cmd_obs(env)[0, 2].item()) <= 0.0101


# ------------------------------------------------------------------------------ BallKickLaunch (card t_cc54e853)
L = "Mjlab-BallKickLaunch-Flat-MicroDuck"


def test_launch_cfg_differs_from_reach_only_in_kick_pay():
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import LAUNCH_DIR_FLOOR, LAUNCH_SPEED_SCALE
    for play in (False, True):
        r, l = load_env_cfg(R, play=play), load_env_cfg(L, play=play)
        tr, tl = _terms(r), _terms(l)
        assert set(tr) - set(tl) == {"kick_pay", "kick_overshoot"} and set(tl) - set(tr) == {"kick_launch"}
        for k in set(tr) & set(tl):
            assert tr[k] == tl[k], k
        f, w, p = tl["kick_launch"]
        assert f is mdp.kick_launch_pay and w > 0
        assert p == {"dir_std_deg": AIM_DIR_STD_DEG, "floor": LAUNCH_DIR_FLOOR, "speed_scale": LAUNCH_SPEED_SCALE,
                     "window_s": KICK_WINDOW_S} and LAUNCH_DIR_FLOOR < AIM_DIR_FLOOR
        assert "reach" not in l.curriculum and l.events["kick_reach"].params["reach"] == 1.0   # warm from reach@499
        assert set(l.curriculum) == set(r.curriculum) - {"reach"}
        assert list(r.events) == list(l.events)
    assert load_rl_cfg(L).experiment_name == "ball_kick_launch"


def test_launch_pay_scores_the_launch_symmetrically():
    env, kr = _fake()                                    # v* = 1.0, 0.6, 1.4
    _step(env, [[1.0, 0.0]] * 3)                         # touch at t = 0.02 (the env computes rewards every step)
    assert (mdp.kick_launch_pay(env) == 0).all() and kr.touched.all() and not kr.launched.any()
    steps = round(mdp.KICK_LAUNCH_S / 0.02)
    for _ in range(steps - 1):
        _step(env, [[1.0, 0.0]] * 3)
        assert (mdp.kick_launch_pay(env) == 0).all()
    _step(env, [[1.0, 0.0]] * 3)                         # launch latched at 1.0 m/s along the aim
    exp = torch.exp(-(torch.tensor([1.0, 0.6, 1.4]) - 1.0).abs() / 0.3)
    assert torch.allclose(mdp.kick_launch_pay(env, floor=0.1, speed_scale=0.3), exp, atol=1e-5)
    assert kr.launched.all()
    # 0.4 over v* (0.6 row) costs exactly as much as 0.4 under (1.4 row): symmetric
    pay = mdp.kick_launch_pay(env, floor=0.1, speed_scale=0.3)
    assert torch.isclose(pay[1], pay[2])
    # later ball deceleration changes nothing: the launch is latched
    for _ in range(5):
        _step(env, [[0.3, 0.0]] * 3)
        mdp.kick_launch_pay(env)
    assert torch.allclose(mdp.kick_launch_pay(env, floor=0.1, speed_scale=0.3), exp, atol=1e-5)
    # window end (1 s after the touch) -> 0
    while env.episode_length_buf[0] * 0.02 - kr.t_touch[0] <= KICK_WINDOW_S:
        _step(env, [[0.3, 0.0]] * 3)
        mdp.kick_launch_pay(env)
    assert (mdp.kick_launch_pay(env) == 0).all()


def test_launch_direction_gate_floor():
    env, kr = _fake()
    _step(env, [[0.0, 1.0]] * 3)                         # struck straight LEFT (90 deg off the aim)
    mdp.kick_launch_pay(env)
    for _ in range(round(mdp.KICK_LAUNCH_S / 0.02)):
        _step(env, [[0.0, 1.0]] * 3)
        mdp.kick_launch_pay(env)
    pay = mdp.kick_launch_pay(env, floor=0.1, speed_scale=0.3)
    assert torch.allclose(pay, 0.1 * torch.exp(-kr.vstar / 0.3), atol=1e-5)   # v_fwd = 0, floor only


# ------------------------------------------------------------------- BallKickLaunchDirLaplace (Filip 15 Dec)
LL = "Mjlab-BallKickLaunchDirLaplace-Flat-MicroDuck"


def test_dir_laplace_cfg_changes_only_the_direction_shape():
    for play in (False, True):
        l, ll = load_env_cfg(L, play=play), load_env_cfg(LL, play=play)
        tl, tll = _terms(l), _terms(ll)
        assert set(tl) == set(tll)
        for k in tl:
            if k != "kick_launch":
                assert tl[k] == tll[k], k
        p0, p1 = tl["kick_launch"][2], tll["kick_launch"][2]
        assert tl["kick_launch"][:2] == tll["kick_launch"][:2]
        assert p1 == {**p0, "dir_std_deg": 20.0, "dir_shape": "laplace"}
        assert list(l.events) == list(ll.events) and set(l.curriculum) == set(ll.curriculum)
    assert load_rl_cfg(LL).experiment_name == "ball_kick_launch_dirlaplace"


def test_dir_laplace_has_slope_where_the_gauss_is_flat():
    env, kr = _fake()
    kr.vstar[:] = 1.0
    deg = torch.tensor([10.0, 30.0, 35.0])
    v = torch.stack([torch.cos(torch.deg2rad(deg)), torch.sin(torch.deg2rad(deg))], 1)
    v = v / torch.cos(torch.deg2rad(deg))[:, None]                  # v_fwd = 1.0 = v* -> speed factor 1
    _step(env, v)
    mdp.kick_launch_pay(env)
    for _ in range(round(mdp.KICK_LAUNCH_S / 0.02)):
        _step(env, v)
        mdp.kick_launch_pay(env)
    lap = mdp.kick_launch_pay(env, dir_std_deg=20.0, floor=0.1, dir_shape="laplace")
    gau = mdp.kick_launch_pay(env, dir_std_deg=12.0, floor=0.1)
    assert torch.allclose(lap, 0.1 + 0.9 * torch.exp(-deg / 20.0), atol=1e-4)
    assert torch.allclose(gau, 0.1 + 0.9 * torch.exp(-(deg / 12.0) ** 2), atol=1e-4)
    assert (lap[1] - lap[2]) > 20 * (gau[1] - gau[2])               # 30 -> 35 deg: Laplace still pays the improvement
