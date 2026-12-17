"""gpu_play helpers: explicit --skill kick_mode resolution and NaN-world exclusion from summaries. CPU only."""
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import options as O

GAME = Path(__file__).resolve().parents[1] / "scripts" / "football" / "game"


@pytest.fixture(scope="module")
def GP():
    env = dict(os.environ)
    try:
        spec = importlib.util.spec_from_file_location("gpu_play", GAME / "gpu_play.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        os.environ.clear()
        os.environ.update(env)
    return mod


def test_resolve_kick_mode_preserves_explicit_skill_lineup(GP):
    sc_arg, keys = GP.parse_skill_args(skill="kick_mode=lineup")
    assert keys == {"kick_mode"}
    sc, _, _ = GP.resolve_kick_mode("hier-kick2", "hier-dribble", sc_arg, None, keys)
    assert sc.kick_mode == "lineup"

    # other --skill overrides still infer kick_mode from controllers
    sc_arg, keys = GP.parse_skill_args(skill="kick2_turn=true")
    sc, km_b, km_r = GP.resolve_kick_mode("hier-kick2", "hier-dribble", sc_arg, None, keys)
    assert sc.kick_mode == "mixed" and km_b == "reach" and km_r == "lineup" and sc.kick2_turn is True

    # explicit --kick-mode takes precedence over --skill kick_mode=...
    sc_arg, keys = GP.parse_skill_args(skill="kick_mode=lineup")
    sc, km_b, km_r = GP.resolve_kick_mode("hier-dribble", "hier-dribble", sc_arg, "reach", keys)
    assert sc.kick_mode == "reach" and km_b == "reach" and km_r == "reach"

    # programmatic SkillCfg(kick_mode="reach") without skill_keys is preserved
    sc, _, _ = GP.resolve_kick_mode("hier-dribble", "hier-dribble", O.SkillCfg(kick_mode="reach"))
    assert sc.kick_mode == "reach"


def _dummy_layer_stats(W, steps, NPT):
    L = {k: torch.zeros(W, 2) for k in O.STAT_KEYS}
    L["kick_goals"] = torch.zeros(W, 2)
    for p in O.PHASE_NAMES:
        L[f"steps_{p}"] = torch.zeros(W, 2)
    L["steps_walk"][:] = steps * F.LL_PER_HL * NPT
    return L


def test_summarize_play_excludes_nan_worlds_and_guards_empty(GP):
    W, steps, NPT = 4, 10, 2
    swap = torch.tensor([False, False, True, True])
    # worlds 0 and 2 are clean; worlds 1 and 3 are NaN with bogus values
    score = torch.tensor([[3.0, 1.0], [99.0, 0.0], [0.0, 2.0], [0.0, 88.0]])
    falls = torch.tensor([[1.0, 2.0], [50.0, 50.0], [3.0, 0.0], [40.0, 40.0]])
    poss = torch.tensor([[6.0, 2.0], [10.0, 0.0], [2.0, 4.0], [0.0, 10.0]])
    rec = torch.tensor([[0.5, 1.0], [20.0, 20.0], [2.0, 1.5], [30.0, 30.0]])
    ball_x = torch.tensor([4.0, float("nan"), -6.0, float("nan")])
    deep_n = torch.tensor([
        [[8.0, 2.0], [5.0, 5.0]],
        [[10.0, 0.0], [10.0, 0.0]],
        [[9.0, 1.0], [6.0, 4.0]],
        [[10.0, 0.0], [10.0, 0.0]],
    ])
    role_sw = torch.tensor([[2.0, 1.0], [99.0, 99.0], [3.0, 4.0], [99.0, 99.0]])
    nan_w = torch.tensor([False, True, False, True])
    L = _dummy_layer_stats(W, steps, NPT)
    L["kicks"][:] = torch.tensor([[2.0, 0.0], [99.0, 99.0], [1.0, 4.0], [99.0, 99.0]])
    L["steps_walk"][[1, 3]] = 0.0
    L["steps_kick"][[1, 3]] = steps * F.LL_PER_HL * NPT

    s, per = GP.summarize_play(score, falls, poss, rec, ball_x, deep_n, role_sw, swap, nan_w,
                               steps, 2.0, NPT, layer_stats=L, layer_kick_mode="lineup", bw="avgvx", rw="avgvx")
    assert len(per) == W and s["matches"] == W and s["nan_worlds"] == 2
    # world 0 (unswapped): blue=3, red=1 (diff +2); world 2 (swapped): blue=2, red=0 (diff +2)
    assert s["blue_goals_per_match"] == pytest.approx(2.5)
    assert s["red_goals_per_match"] == pytest.approx(0.5)
    assert s["goal_diff_per_match"] == pytest.approx(2.0)
    assert s["goal_diff_sem"] == pytest.approx(0.0)
    assert s["blue_win"] == pytest.approx(1.0) and s["draw"] == 0.0 and s["blue_loss"] == 0.0
    assert s["blue_falls_per_match"] == pytest.approx(0.5)
    assert s["red_falls_per_match"] == pytest.approx(2.5)
    assert s["blue_possession"] == pytest.approx(0.5)
    assert s["red_possession"] == pytest.approx(0.2)
    # world 0 bx=+0.4, world 2 swapped bx=+0.6 -> mean +0.5
    assert s["mean_ball_x_blue_attack"] == pytest.approx(0.5)
    assert s["blue_roles"]["last_man_top_share"] == pytest.approx(0.7)
    assert s["blue_roles"]["fixed_last_man_matches"] == pytest.approx(0.0)
    assert s["blue_skills"]["kicks"] == pytest.approx(3.0)
    assert s["red_skills"]["kicks"] == pytest.approx(0.5)
    assert s["blue_skills"]["time_share"]["walk"] == pytest.approx(1.0)
    assert s["blue_skills"]["time_share"]["kick"] == pytest.approx(0.0)

    # single clean world -> sem is nan, metrics valid
    one_ok = torch.tensor([False, True, True, True])
    s1, _ = GP.summarize_play(score, falls, poss, rec, ball_x, deep_n, role_sw, swap, one_ok, steps, 2.0, NPT)
    assert s1["nan_worlds"] == 3 and s1["blue_goals_per_match"] == pytest.approx(3.0)
    assert math.isnan(s1["goal_diff_sem"])

    # all NaN -> nan_worlds == W, metrics are nan, no exception
    all_nan = torch.ones(W, dtype=torch.bool)
    s0, _ = GP.summarize_play(score, falls, poss, rec, ball_x, deep_n, role_sw, swap, all_nan,
                              steps, 2.0, NPT, layer_stats=L, layer_kick_mode="lineup", bw="avgvx", rw="avgvx")
    assert s0["nan_worlds"] == W and math.isnan(s0["blue_goals_per_match"])
    assert math.isnan(s0["goal_diff_per_match"]) and math.isnan(s0["goal_diff_sem"])
    assert math.isnan(s0["blue_possession_share"]) and math.isnan(s0["mean_ball_x_blue_attack"])
    assert math.isnan(s0["blue_roles"]["last_man_top_share"])
    assert math.isnan(s0["blue_skills"]["kicks"]) and math.isnan(s0["blue_skills"]["time_share"]["walk"])
