"""Scripted HIERARCHICAL team: the scripted walk-only team (gpu_env.scripted_team_t) with its
attacker upgraded to choose between skills (football/options.py).

Roles as in the walk-only scripted team (attacker = the teammate closest to the ball, not
fallen; defender in front of the own goal; supporter behind the ball on the far side). The
defender and the supporter keep their walk-only behaviour. The attacker, each HL step (0.2 s):

  1. SHOOT  if kicking is on, the ball is within shoot_range of the opponent goal centre at
            an angle |a| < shoot_angle_deg off the pitch axis, the attacker is within
            kick_reach of the ball AND behind it (robot->ball within kick_behind_deg of
            ball->goal: the walk logic brings it there faster than the line-up's orbit, which
            takes 5-7 s from a random side, skill_check.py) and the ball is slower than
            ball_still: KICK(target = opponent goal centre). A line-up already running keeps
            going (the option ends itself: timeout, ball gone, fall).
  2. DRIBBLE if dribbling is on and the ball sits in front of the attacker's feet
            (robot frame x in [0, dribble_x], |y| < dribble_y): DRIBBLE(target = ball + 1 m
            along the scripted push direction, i.e. toward the goal, bent away from the boards).
  3. WALK   otherwise: the scripted attacker's walk action (get behind the ball, push it).

Variants: `hier` (kick + dribble), `hier-kick`, `hier-dribble` (HIER_VARIANTS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import options as O
from mjlab_microduck.football.gpu_env import _push_direction_t, scripted_team_t, team_frame_t


@dataclass(frozen=True)
class HierCfg:
    kick: bool = True
    dribble: bool = True
    shoot_range: float = 1.5           # m, ball to the opponent goal centre
    shoot_angle_deg: float = 60.0      # max angle of the ball -> goal line off the pitch axis
    kick_reach: float = 0.45           # m, attacker to ball, to start a line-up ...
    kick_behind_deg: float = 35.0      # ... from behind the ball: robot->ball within this of ball->goal
    ball_still: float = 0.3            # m/s, no line-up on a faster ball
    dribble_x: float = 0.30            # m, ball ahead of the attacker's root
    dribble_y: float = 0.15            # m, ball beside it
    dribble_lookahead: float = 1.0     # m, dribble target distance past the ball


HIER_VARIANTS = {
    "hier": HierCfg(),
    "hier-kick": HierCfg(dribble=False),
    "hier-dribble": HierCfg(kick=False),
}


def hier_cfg(spec: str) -> HierCfg:
    """'hier', 'hier-kick', 'hier-dribble', optionally ':key=value,...' overrides (floats/bools)."""
    name, _, over = spec.partition(":")
    cfg = HIER_VARIANTS[name]
    for kv in filter(None, over.split(",")):
        k, v = kv.split("=")
        cur = getattr(cfg, k)
        cfg = replace(cfg, **{k: (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else float(v)})
    return cfg


def hier_team_t(st, team, pitch, layer: O.OptionLayer, cfg: HierCfg = HierCfg()):
    """Returns walk actions (W, npt) long, options (W, npt) long, targets (W, npt, 2) WORLD frame."""
    acts = scripted_team_t(st, team, pitch)
    s = team_frame_t(st, team)
    pos, yaw, fallen, b, bv = s["pos"], s["yaw"], s["fallen"], s["ball_pos"], s["ball_vel"]
    Wn, N = pos.shape[:2]
    npt = N // 2
    dev = pos.device
    ar = torch.arange(Wn, device=dev)
    ids = torch.arange(team * npt, (team + 1) * npt, device=dev)
    dball = torch.linalg.norm(pos[:, ids] - b[:, None], dim=-1) + 10.0 * fallen[:, ids].float()
    att = dball.argmin(1)                                    # local index, as scripted_team_t
    ga = ids[att]
    p, y = pos[ar, ga], yaw[ar, ga]
    goal = torch.tensor([pitch.L2, 0.0], device=dev)
    to_goal = goal - b
    d_goal = torch.linalg.norm(to_goal, dim=-1)
    ang = torch.atan2(to_goal[:, 1], to_goal[:, 0]).abs()
    d_att = torch.linalg.norm(b - p, dim=-1)
    behind = ((b - p) * to_goal).sum(-1) > math.cos(math.radians(cfg.kick_behind_deg)) * d_att * d_goal
    phase = layer.phase[:, ids]                              # (W, npt)
    lining = phase[ar, att] == O.PH_LINEUP
    shoot = (cfg.kick & (d_goal < cfg.shoot_range) & (ang < math.radians(cfg.shoot_angle_deg))
             & (d_att < cfg.kick_reach) & behind & (torch.linalg.norm(bv, dim=-1) < cfg.ball_still)) | (cfg.kick & lining)
    rel = b - p
    c, sn = torch.cos(y), torch.sin(y)
    rx, ry = c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]
    drib = cfg.dribble & (rx > 0.0) & (rx < cfg.dribble_x) & (ry.abs() < cfg.dribble_y)
    u = _push_direction_t(b, pitch)
    opt_att = torch.where(shoot, O.OPT_KICK, torch.where(drib, O.OPT_DRIBBLE, O.OPT_WALK))
    tgt_att = torch.where(shoot[:, None], goal.expand(Wn, 2), b + cfg.dribble_lookahead * u)
    opts = torch.full((Wn, npt), O.OPT_WALK, dtype=torch.long, device=dev)
    opts[ar, att] = opt_att
    tgts = torch.zeros(Wn, npt, 2, device=dev)
    tgts[ar, att] = tgt_att
    if team == 1:                                            # team frame -> world (180 deg rotation)
        tgts = -tgts
    return acts, opts, tgts
