"""Skills as options (football/options.py) + the scripted hierarchical team (football/hier_team.py).

The walk-only 12-command game must stay exactly the original: with no option layer the physics
takes the original code path, and an option layer whose robots all WALK reproduces it bit for bit
(CPU warp is deterministic). The skill observation constants must equal what each skill was trained on."""

import math
import os
from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import options as O
from mjlab_microduck.football import walkers
from mjlab_microduck.football.gpu_env import scripted_team_t
from mjlab_microduck.football.hier_team import HierCfg, hier_cfg, hier_team_t

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKILL_FILES = ("ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt", "ckpts/pollen-stand/model_9750.pt",
               O.SkillCfg.dribble, O.SkillCfg.kick)
need_ckpts = pytest.mark.skipif(not all(os.path.exists(os.path.join(REPO, p)) for p in SKILL_FILES),
                                reason="local skill checkpoints missing")


def test_default_walkers_keep_the_original_getup():
    for name in ("velstand", "avgvx", "avgvx-nogetup"):
        assert walkers.WALKERS[name].getup_max_s is None          # the unstick is opt-in
    assert walkers.WALKERS["avgvx-unstick"].getup_max_s == 2.0


def test_skill_obs_constants_match_training():
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import AIM_GAIN, AIM_RANGE_DEG, SEE_EST_STD, SEE_NOMINAL, SEE_OBS_SCALE
    from mjlab_microduck.tasks.microduck_dribble_env_cfg import BALL_DIR_HEADING_CLIP, BALL_DIR_SPEED
    c = O.SkillCfg()
    assert c.kick_spot == SEE_NOMINAL and c.kick_obs_scale == SEE_OBS_SCALE and c.kick_aim_gain == AIM_GAIN
    assert c.kick_est_std == SEE_EST_STD and c.aim_max_deg == AIM_RANGE_DEG
    assert BALL_DIR_HEADING_CLIP == 1.0 and BALL_DIR_SPEED[0] <= c.dribble_speed <= BALL_DIR_SPEED[1]
    assert O.TWIST == slice(48, 51) and O.HEAD == slice(51, 55) and walkers.CMD_SLICE == slice(48, 61)


def test_lineup_twist_at_the_spot_is_zero_and_behind_walks_forward():
    aim = torch.tensor([0.3])
    b = torch.tensor([[0.5, -0.2]])
    sx, sy = O.SkillCfg.kick_spot
    c, s = math.cos(0.3), math.sin(0.3)
    spot = b - torch.tensor([[c * sx - s * sy, s * sx + c * sy]])
    tw = O.lineup_twist(spot, aim, b, aim, O.SkillCfg.kick_spot)
    assert torch.allclose(tw, torch.zeros(1, 3))
    behind = b - 0.4 * torch.tensor([[c, s]])
    tw = O.lineup_twist(behind, aim, b, aim, O.SkillCfg.kick_spot)
    assert tw[0, 0] > 0.1 and abs(float(tw[0, 2])) < 0.7


def _state(W=1, npt=3):
    N = 2 * npt
    pos = torch.zeros(W, N, 2)
    pos[:, :, 0] = torch.linspace(-1.2, 1.2, N)
    pos[:, :, 1] = 0.7
    return dict(pos=pos, yaw=torch.zeros(W, N), vel=torch.zeros(W, N, 2), fallen=torch.zeros(W, N, dtype=torch.bool),
                ball_pos=torch.zeros(W, 2), ball_vel=torch.zeros(W, 2))


@pytest.mark.parametrize("team", [0, 1])
def test_hier_team_options(team):
    npt = 3
    layer = SimpleNamespace(phase=torch.zeros(1, 2 * npt, dtype=torch.long))
    sign = 1.0 if team == 0 else -1.0
    st = _state()
    att = team * npt                                     # make robot `att` the attacker
    # 1) ball 1 m from the opponent goal, attacker 0.3 m behind it, facing it -> KICK at the goal centre
    st["ball_pos"][:] = torch.tensor([sign * (F.FIELD_L / 2 - 1.0), 0.0])
    st["pos"][0, att] = st["ball_pos"][0] - sign * torch.tensor([0.3, 0.0])
    st["yaw"][0, att] = 0.0 if team == 0 else math.pi
    acts, opts, tg = hier_team_t(st, team, F.DEFAULT_PITCH, layer, HierCfg())
    assert torch.equal(acts, scripted_team_t(st, team, F.DEFAULT_PITCH))
    assert int(opts[0, 0]) == O.OPT_KICK and (opts[0, 1:] == O.OPT_WALK).all()
    assert torch.allclose(tg[0, 0], torch.tensor([sign * F.FIELD_L / 2, 0.0]))
    # 2) far from goal, ball at the attacker's feet -> DRIBBLE toward the goal side
    st["ball_pos"][:] = torch.tensor([-sign * 0.8, 0.0])
    st["pos"][0, att] = st["ball_pos"][0] - sign * torch.tensor([0.15, 0.0])
    acts, opts, tg = hier_team_t(st, team, F.DEFAULT_PITCH, layer, HierCfg())
    assert int(opts[0, 0]) == O.OPT_DRIBBLE and float(sign * (tg[0, 0, 0] - st["ball_pos"][0, 0])) > 0.5
    # ... unless dribbling is off; kick-only with the ball far from goal -> WALK
    _, opts, _ = hier_team_t(st, team, F.DEFAULT_PITCH, layer, hier_cfg("hier-kick"))
    assert int(opts[0, 0]) == O.OPT_WALK
    # 3) a running line-up keeps asking for the kick
    layer.phase[0, att] = O.PH_LINEUP
    _, opts, _ = hier_team_t(st, team, F.DEFAULT_PITCH, layer, HierCfg())
    assert int(opts[0, 0]) == O.OPT_KICK


def test_hier_cfg_overrides():
    c = hier_cfg("hier-kick:shoot_range=2.5,dribble=true")
    assert c.shoot_range == 2.5 and c.dribble and c.kick


def _phys(walker, W=2, seed=3):
    from mjlab_microduck.football.gpu_physics import GpuFootballPhysics, GpuPhysicsCfg
    return GpuFootballPhysics(GpuPhysicsCfg(num_worlds=W, device="cpu", walker=walker, n_per_team=1, seed=seed))


@need_ckpts
def test_all_walk_option_layer_reproduces_the_walk_only_game_bitwise():
    """CPU warp: the original path vs an option layer with every robot on WALK, same seed and twists."""
    ids = torch.arange(2)
    twists = torch.tensor([[[0.3, 0.0, 0.4], [0.0, 0.0, -1.0]], [[-0.3, 0.0, 0.0], [0.4, 0.0, 0.8]]])
    runs = []
    for with_layer in (False, True):
        torch.manual_seed(0)
        ph = _phys("avgvx")
        if with_layer:
            ph.option_layer = O.OptionLayer(ph, walker_names=("avgvx",))
        ph.reset(ids)
        q = []
        for k in range(6):
            if with_layer:
                ph.option_layer.request(torch.zeros(2, 2, dtype=torch.long))
            ph.hl_step(twists * (1 if k % 2 == 0 else -1))
            q.append(ph.qpos.clone())
        runs.append((torch.stack(q), ph.recover_steps.clone(), ph.last_action.clone()))
    for a, b in zip(*runs):
        assert torch.equal(a, b)


@need_ckpts
def test_board_guard_removes_only_the_into_board_component():
    ph = _phys("avgvx", W=4)
    L2, W2 = ph.cfg.pitch.L2, ph.cfg.pitch.W2
    # robot 0 of each world: (x, y, yaw); robot 1 parked mid-field
    poses = torch.tensor([[L2 - 0.1, 0.7, 0.0],              # facing the end board, beside the goal -> blocked
                          [L2 - 0.1, 0.0, 0.0],              # facing the goal mouth -> free
                          [0.0, W2 - 0.1, math.pi / 2],      # facing the side board -> blocked
                          [L2 - 0.1, 0.7, math.pi]])         # back to the end board, walking away -> free
    players = torch.zeros(4, 2, 3)
    players[:, 0] = poses
    ph.reset(torch.arange(4), players=players)
    tw = torch.tensor([0.3, 0.0, 0.2]).expand(4, 2, 3).clone()
    out = ph.board_guard(tw, 0.15)
    assert abs(float(out[0, 0, 0])) < 1e-4 and abs(float(out[2, 0, 0])) < 1e-4
    assert torch.allclose(out[1, 0], tw[1, 0], atol=1e-4) and torch.allclose(out[3, 0], tw[3, 0], atol=1e-4)
    assert torch.allclose(out[:, :, 2], tw[:, :, 2])            # turning is never touched
    assert torch.allclose(out[:, 1], tw[:, 1], atol=1e-4)       # mid-field robots untouched


@need_ckpts
def test_kick_option_feeds_the_kick_policy_its_trained_command_block():
    ph = _phys("avgvx", W=1)
    lay = O.OptionLayer(ph, walker_names=("avgvx",))
    ph.option_layer = lay
    ph.reset(torch.arange(1))
    seen = {}
    real_kick = lay.kick

    def spy(o):
        seen["cmd"] = o[..., walkers.CMD_SLICE].clone()
        return real_kick(o)
    lay.kick = spy
    lay.phase[:] = O.PH_KICK
    lay.kick_est[:] = torch.tensor([0.01, -0.02])
    lay.aim_in[:] = math.radians(10)
    ph.ll_step()
    cmd = seen["cmd"][0, 0]
    c = O.SkillCfg()
    exp = torch.zeros(13)
    exp[3:6] = torch.tensor([0.01 * c.kick_obs_scale, -0.02 * c.kick_obs_scale,
                             math.radians(10) * c.kick_aim_gain * c.kick_obs_scale])
    assert torch.allclose(cmd, exp)
    assert not ph.recovering.any()                     # no get-up inside a running kick
