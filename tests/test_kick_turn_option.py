"""Option A (turn-then-kick, card t_e3797640): the pivot controller and the kick map in football/options.py."""
import math

import torch

from mjlab_microduck.football import options as O


def test_kick2_plan_matches_the_option_layer_map():
    c = O.SkillCfg()
    # ball on the spot, aim straight ahead: the map predicts off deg left, the aim input cancels it
    a, r = O.kick2_plan(c, torch.tensor(0.105), torch.tensor(c.kick2_approach_spot[1]), torch.tensor(0.0))
    assert abs(float(a) + c.kick2_off_deg / c.kick2_gain) < 1e-4 and abs(float(r)) < 1e-4
    # aim 40 deg left of the trunk: aim input clips at +30 -> residual = 40 - off - 0.458 * 30 > 0 (turn left)
    a, r = O.kick2_plan(c, torch.tensor(0.105), torch.tensor(c.kick2_approach_spot[1]), torch.tensor(math.radians(40)))
    assert float(a) == c.kick2_aim_max_deg
    assert abs(float(r) - (40 - c.kick2_off_deg - c.kick2_gain * 30)) < 1e-3


def test_turn_twist_pivots_about_the_ball():
    c = O.SkillCfg(kick2_turn=True)
    sx, sy = c.kick2_approach_spot
    tw = O.turn_twist(c, torch.tensor(sx), torch.tensor(sy), torch.tensor(30.0))     # aim far left
    vx, vy, w = tw.tolist()
    assert abs(w - c.kick2_turn_w) < 1e-6                      # turn left at the max rate
    assert abs(vy + O.VY_MIN) < 1e-6                          # side-step right = rotate about the ball ahead
    tw = O.turn_twist(c, torch.tensor(sx), torch.tensor(sy), torch.tensor(-30.0))
    assert abs(float(tw[2]) + c.kick2_turn_w) < 1e-6 and abs(float(tw[1]) - O.VY_MIN) < 1e-6
    # inside the tolerance and the ball on the spot: no yaw floor, no stepping
    tw = O.turn_twist(c, torch.tensor(sx), torch.tensor(sy), torch.tensor(2.0))
    assert tw[0] == 0 and tw[1] == 0 and abs(float(tw[2])) < 0.1
    # a pure turn in place would not change the launch direction much: the ball's lateral shift at x 0.15 m
    # (per_cm * 100 * x deg per rad) cancels most of the heading change, hence the pivot
    assert c.kick2_per_cm * 100 * 0.15 / math.degrees(1) > 0.9


def test_turn_defaults_off():
    assert O.SkillCfg().kick2_turn is False
