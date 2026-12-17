"""Skill selector: SMDP advantage bookkeeping (football/smdp.py) + the 15-option action interface
(football/selector.py). CPU only, no checkpoints needed."""

import math
from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import options as O
from mjlab_microduck.football import selector as S
from mjlab_microduck.football.hier_team import HierCfg, hier_team_t
from mjlab_microduck.football.smdp import chain_gae, decision_chain, smdp_gae

G, L = 0.99, 0.95


def _train_gpu_gae(rew, done, val, fval, last_v, gamma, lam):
    """Verbatim copy of scripts/football/game/train_gpu.py's GAE loop (T, W, N)."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    gae = torch.zeros_like(rew[0])
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else val[t + 1]
        d = done[t][:, None]
        nv = d * fval[t] + (1 - d) * nv
        delta = rew[t] + gamma * nv - val[t]
        gae = delta + gamma * lam * (1 - d) * gae
        adv[t] = gae
    return adv


# ------------------------------------------------------------------ (a) committed ticks give no samples
def test_committed_robot_gives_no_samples_and_its_rewards_go_to_the_open_decision():
    T = 16
    committed = torch.zeros(T, 1, 2, dtype=torch.bool)
    committed[3:13, 0, 0] = True                       # robot 0 committed for 10 ticks (a KICK from tick 2)
    recovering = torch.zeros(1, 2, dtype=torch.bool)
    dec = torch.stack([S.decision_mask(SimpleNamespace(committed=lambda c=committed[t]: c), recovering)
                       for t in range(T)])
    assert not dec[3:13, 0, 0].any() and dec[:3, 0, 0].all() and dec[13:, 0, 0].all()
    assert dec[:, 0, 1].all()
    rew = torch.zeros(T, 1, 2)
    rew[12, 0, 0] = 1.0                                # e.g. the kick's ball progress pays at the end
    val = torch.zeros(T, 1, 2)
    done = torch.zeros(T, 1, 1, dtype=torch.bool)
    adv, valid, k = smdp_gae(rew, done, dec, val, torch.zeros(T, 1, 2), torch.zeros(1, 2), G, L)
    assert int(valid[3:13, 0, 0].sum()) == 0           # 0 samples while committed
    assert int(valid[:, 0, 0].sum()) == T - 10
    assert int(k[2, 0, 0]) == 11                       # the KICK decision stayed open 11 ticks
    assert math.isclose(float(adv[2, 0, 0]), G ** 10, rel_tol=1e-6)   # r at tick 12 = 10 ticks after the decision
    assert float(adv[:2, 0, 0].abs().max()) > 0        # ... and flows back through the chain
    assert torch.equal(valid[:, 0, 1], dec[:, 0, 1])   # the free robot: a sample on every tick


def test_recovering_robot_gets_no_decision():
    layer = SimpleNamespace(committed=lambda: torch.tensor([[False, False, True]]))
    m = S.decision_mask(layer, torch.tensor([[False, True, False]]))
    assert m.tolist() == [[True, False, False]]


# ------------------------------------------------------------------ (b) hand-computed 3 decisions, k = 1, 5, 2
def test_three_decisions_k_1_5_2_match_the_hand_computation():
    r = [1.0, 0.0, 0.5, 0.0, 0.0, -1.0, 2.0, 0.3]      # 8 ticks
    dticks = [0, 1, 6]                                  # decisions at ticks 0, 1, 6 -> k = 1, 5, 2
    V = [0.2, -0.1, 0.4]
    v_end = 0.7
    # by hand
    R0 = 1.0
    R1 = 0.0 + G * 0.5 + G ** 2 * 0.0 + G ** 3 * 0.0 + G ** 4 * (-1.0)
    R2 = 2.0 + G * 0.3
    d2 = R2 + G ** 2 * v_end - V[2]
    d1 = R1 + G ** 5 * V[2] - V[1]
    d0 = R0 + G * V[1] - V[0]
    A2 = d2
    A1 = d1 + (G * L) ** 5 * A2
    A0 = d0 + (G * L) * A1
    chain = decision_chain(r, dticks, G)
    assert [c[1] for c in chain] == [1, 5, 2]
    assert all(math.isclose(c[2], R, rel_tol=1e-12) for c, R in zip(chain, (R0, R1, R2)))
    ref = chain_gae(chain, V, v_end, G, L)
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(ref, (A0, A1, A2)))
    # the batched tick recursion gives the same numbers
    T = len(r)
    rew = torch.tensor(r, dtype=torch.float64)[:, None]
    dec = torch.zeros(T, 1, dtype=torch.bool)
    dec[dticks] = True
    val = torch.zeros(T, 1, dtype=torch.float64)
    val[dticks, 0] = torch.tensor(V, dtype=torch.float64)
    adv, valid, k = smdp_gae(rew, torch.zeros(T, 1, dtype=torch.bool), dec, val, torch.zeros_like(val),
                             torch.tensor([v_end], dtype=torch.float64), G, L)
    assert k[dticks, 0].tolist() == [1, 5, 2] and valid[:, 0].tolist() == dec[:, 0].tolist()
    for t, A in zip(dticks, (A0, A1, A2)):
        assert math.isclose(float(adv[t, 0]), A, rel_tol=1e-9)


def test_episode_end_mid_option_bootstraps_with_the_final_value_and_nan_drops_the_open_decision():
    T = 6
    rew = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])[:, None]
    dec = torch.zeros(T, 1, dtype=torch.bool)
    dec[[0, 3, 4], 0] = True                           # decision at 0 open over ticks 0-2, episode ends after 2
    done = torch.zeros(T, 1, dtype=torch.bool)
    done[2] = True
    val = torch.full((T, 1), 0.5)
    fval = torch.zeros(T, 1)
    fval[2] = 2.0                                      # V(final state of the episode)
    adv, valid, k = smdp_gae(rew, done, dec, val, fval, torch.zeros(1), G, L)
    assert int(k[0, 0]) == 3
    assert math.isclose(float(adv[0, 0]), G * 1.0 + G ** 3 * 2.0 - 0.5, rel_tol=1e-6)   # no A of the next episode
    nan = torch.zeros(T, 1, dtype=torch.bool)
    nan[2] = True
    _, valid, _ = smdp_gae(rew, done, dec, val, fval, torch.zeros(1), G, L, nan=nan)
    assert valid[:, 0].tolist() == [False, False, False, True, True, False]


def test_nan_dropped_decision_does_not_leak_advantage_to_earlier_decision():
    T = 5
    rew = torch.tensor([0.4, 0.2, 0.3, 0.5, 0.0], dtype=torch.float64)[:, None]
    dec = torch.zeros(T, 1, dtype=torch.bool)
    dec[[0, 1], 0] = True                              # two decisions before the NaN at t=3
    done = torch.zeros(T, 1, dtype=torch.bool)
    done[3] = True
    nan = torch.zeros(T, 1, dtype=torch.bool)
    nan[3] = True
    val = torch.tensor([0.1, 0.6, 0.0, 0.0, 0.0], dtype=torch.float64)[:, None]
    expected_a0 = 0.4 + G * 0.6 - 0.1                  # R_0 + gamma^k * V(s_1) - V(s_0), zero leakage from adv[1]
    for bad_v in (999.0, float("nan")):
        fval = torch.zeros(T, 1, dtype=torch.float64)
        fval[3] = bad_v
        adv, valid, _ = smdp_gae(rew, done, dec, val, fval, torch.zeros(1, dtype=torch.float64), G, L, nan=nan)
        assert bool(valid[0, 0]) is True
        assert bool(valid[1, 0]) is False
        assert math.isclose(float(adv[0, 0]), expected_a0, rel_tol=1e-12)


# ------------------------------------------------------------------ (c) all-WALK == train_gpu GAE
def test_all_decisions_reduce_to_train_gpu_gae():
    torch.manual_seed(0)
    T, W, N = 32, 8, 6
    rew = torch.randn(T, W, N)
    val, fval, last_v = torch.randn(T, W, N), torch.randn(T, W, N), torch.randn(W, N)
    done = torch.rand(T, W) < 0.08
    ref = _train_gpu_gae(rew, done.float(), val, fval, last_v, G, L)
    adv, valid, k = smdp_gae(rew, done[..., None], torch.ones(T, W, N, dtype=torch.bool), val, fval, last_v, G, L)
    assert torch.allclose(adv, ref, atol=1e-5)
    assert valid.all() and (k == 1).all()


# ------------------------------------------------------------------ action interface
def _state(W=1, npt=3):
    N = 2 * npt
    pos = torch.zeros(W, N, 2)
    pos[:, :, 0] = torch.linspace(-1.2, 1.2, N)
    pos[:, :, 1] = 0.7
    return dict(pos=pos, yaw=torch.zeros(W, N), vel=torch.zeros(W, N, 2), fallen=torch.zeros(W, N, dtype=torch.bool),
                ball_pos=torch.zeros(W, 2), ball_vel=torch.zeros(W, 2))


def test_dims():
    net = S.SelectorAC()
    assert S.N_OPTIONS == 15 and S.sel_actor_dim() == 69 and S.sel_critic_dim() == 106
    assert net.actor(torch.zeros(2, 69)).shape == (2, 15) and net.value(torch.zeros(2, 106)).shape == (2,)


def test_option_obs():
    lay = SimpleNamespace(phase=torch.tensor([[O.PH_WALK, O.PH_KICK]]), t_phase=torch.tensor([[20.0, 2.0]]))
    oo = O.OptionLayer.option_obs(lay)
    assert oo.shape == (1, 2, 7)
    assert oo[0, 0].tolist() == [1, 0, 0, 0, 0, 0, 1.0] and oo[0, 1, O.PH_KICK] == 1 and math.isclose(float(oo[0, 1, 6]), 0.25)


@pytest.mark.parametrize("team", [0, 1])
def test_pass_target_is_the_teammate_closest_to_goal_and_skips_fallen(team):
    st = _state()
    npt = 3
    ids = list(range(team * npt, (team + 1) * npt))
    sgn = 1.0 if team == 0 else -1.0
    # world positions of the team: mate 0 far back, mate 1 middle, mate 2 most advanced
    for i, x in zip(ids, (-1.0, 0.0, 1.0)):
        st["pos"][0, i] = torch.tensor([sgn * x, 0.3])
    yt = 0.3 * sgn                                     # y in the team frame (team 1: rotated 180 deg)
    tg = S.pass_target_t(st, team)                     # team frame
    assert torch.allclose(tg[0, 0], torch.tensor([1.0, yt]))
    assert torch.allclose(tg[0, 1], torch.tensor([1.0, yt]))
    assert torch.allclose(tg[0, 2], torch.tensor([0.0, yt]))     # the striker passes back to the next best
    st["fallen"][0, ids[2]] = True
    tg = S.pass_target_t(st, team)
    assert torch.allclose(tg[0, 0], torch.tensor([0.0, yt]))
    st["fallen"][0, ids[1]] = True
    tg = S.pass_target_t(st, team)
    assert torch.allclose(tg[0, 0], torch.tensor([F.DEFAULT_PITCH.L2, 0.0]))          # nobody -> goal


def test_pass_target_1v1_is_the_goal():
    st = _state(npt=1)
    assert torch.allclose(S.pass_target_t(st, 0)[0, 0], torch.tensor([F.DEFAULT_PITCH.L2, 0.0]))


@pytest.mark.parametrize("team", [0, 1])
def test_hier_actions_map_exactly_onto_the_selector_interface(team):
    """hier_team_t's (option, world target) == selector_to_options(hier_to_selector(...)) for skill options."""
    npt = 3
    layer = SimpleNamespace(phase=torch.zeros(1, 2 * npt, dtype=torch.long))
    sign = 1.0 if team == 0 else -1.0
    att = team * npt
    for ball_x, off in ((F.FIELD_L / 2 - 1.0, 0.3), (-0.8, 0.15)):       # 1) shoot  2) dribble
        st = _state()
        st["ball_pos"][:] = torch.tensor([sign * ball_x, 0.0])
        st["pos"][0, att] = st["ball_pos"][0] - sign * torch.tensor([off, 0.0])
        st["yaw"][0, att] = 0.0 if team == 0 else math.pi
        acts, opts, tg = hier_team_t(st, team, F.DEFAULT_PITCH, layer, HierCfg())
        a = S.hier_to_selector(acts, opts)
        w, o, tg2 = S.selector_to_options(a, st, team)
        assert torch.equal(o, opts)
        skill = opts != O.OPT_WALK
        assert skill.any() and torch.allclose(tg2[skill], tg[skill], atol=1e-6)
        assert torch.equal(w[~skill], acts[~skill])
    assert int(a[0, 0]) == S.A_DRIBBLE


def test_selector_to_options_codes():
    st = _state()
    a = torch.tensor([[3, S.A_DRIBBLE, S.A_PASS]])
    w, o, tg = S.selector_to_options(a, st, 0)
    assert w.tolist() == [[3, 0, 0]] and o.tolist() == [[O.OPT_WALK, O.OPT_DRIBBLE, O.OPT_KICK]]
    assert torch.equal(tg[0, 0], torch.zeros(2))


# ------------------------------------------------------------------ reach kick + pass mapping (15 Dec)
def test_hier_to_selector_tells_a_pass_from_a_shot():
    from mjlab_microduck.football import field as F_
    L2 = F_.DEFAULT_PITCH.L2
    acts = torch.tensor([[3, 4]])
    opts = torch.tensor([[O.OPT_KICK, O.OPT_KICK]])
    for team, gx in ((0, L2), (1, -L2)):
        tg = torch.tensor([[[gx, 0.0], [0.3, -0.2]]])
        a = S.hier_to_selector(acts, opts, tg, team)
        assert a.tolist() == [[S.A_KICK_GOAL, S.A_PASS]]
    assert S.hier_to_selector(acts, opts).tolist() == [[S.A_KICK_GOAL, S.A_KICK_GOAL]]      # legacy call


def test_reach_kick_plan_and_vstar():
    cfg = O.SkillCfg(kick_mode="reach")
    lay = SimpleNamespace(cfg=cfg, pitch=F.Pitch(2.4, 1.6, 0.5))
    # ball on the spot, target straight ahead: aim = -off / gain, residual 0
    a, r = O.OptionLayer.kick2_plan(lay, torch.tensor([0.105]), torch.tensor([cfg.kick2_approach_spot[1]]),
                                    torch.tensor([0.0]))
    assert math.isclose(float(a), -cfg.kick2_off_deg / cfg.kick2_gain, rel_tol=1e-5) and abs(float(r)) < 1e-4
    # a target 40 deg left from the spot is out of reach: the aim clips at 30 and the residual is reported
    a, r = O.OptionLayer.kick2_plan(lay, torch.tensor([0.105]), torch.tensor([-0.042]), torch.tensor([math.radians(40)]))
    assert float(a) == cfg.kick2_aim_max_deg and float(r) > cfg.kick2_ok_deg
    # v*: shot at the goal centre = max; pass from the travel table, clipped
    lay.target = torch.tensor([[[1.2, 0.0], [0.0, 0.0], [0.0, 2.47], [0.0, 9.0]]])
    v = O.OptionLayer._vstar_for(lay, torch.zeros(1, 4, 2))
    assert torch.allclose(v, torch.tensor([[1.4, 0.6, 1.0, 1.4]]), atol=1e-5)


def test_action_mask_and_apply():
    # 1 world, 2v2: r0 at 0.3m (upright mate r1 at 1.0m), r2 at 0.55m (fallen mate r3 at 0.2m)
    st = {
        "pos": torch.tensor([[[0.3, 0.0], [1.0, 0.0], [0.55, 0.0], [0.2, 0.0]]]),
        "fallen": torch.tensor([[False, False, False, True]]),
        "ball_pos": torch.tensor([[0.0, 0.0]]),
    }
    m = S.action_mask(st, dribble_r=0.5, kick_r=0.6)
    assert m.shape == (1, 4, S.N_OPTIONS)
    # WALK (0..11) always allowed
    assert m[..., :S.N_WALK].all()
    # r0: 0.3m + upright mate -> all 3 skills allowed
    assert m[0, 0, S.A_DRIBBLE] and m[0, 0, S.A_KICK_GOAL] and m[0, 0, S.A_PASS]
    # r1: 1.0m -> no skills allowed
    assert not m[0, 1, S.A_DRIBBLE] and not m[0, 1, S.A_KICK_GOAL] and not m[0, 1, S.A_PASS]
    # r2: 0.55m + fallen mate -> KICK_GOAL only (no DRIBBLE, no PASS)
    assert not m[0, 2, S.A_DRIBBLE] and m[0, 2, S.A_KICK_GOAL] and not m[0, 2, S.A_PASS]
    # r3: 0.2m + upright mate r2 -> all 3 skills allowed
    assert m[0, 3, S.A_DRIBBLE] and m[0, 3, S.A_KICK_GOAL] and m[0, 3, S.A_PASS]
    # Masked logits assign ~0 probability to disallowed actions
    logits = torch.zeros(1, 4, S.N_OPTIONS)
    probs = torch.distributions.Categorical(logits=S.apply_action_mask(logits, m)).probs
    assert float(probs[0, 1, S.A_DRIBBLE]) == 0.0
    assert abs(float(probs[0, 1, :S.N_WALK].sum()) - 1.0) < 1e-6
