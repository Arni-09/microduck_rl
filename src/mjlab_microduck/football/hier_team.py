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
    # dynamic second robot (15 Dec, 2v2): instead of the goal mouth, COVER (between the ball and the own goal,
    # cover_m from the ball) when the ball is in the own half or an opponent is closer to it than our attacker, else
    # SUPPORT (support_ahead_m toward the opponent goal + support_side_m to the freer side: a forward pass outlet).
    # A switch needs the other mode's condition to hold for role_hold_s.
    dyn: bool = False
    cover_m: float = 0.6
    support_ahead_m: float = 0.6
    support_side_m: float = 0.5
    role_hold_s: float = 1.0
    # passing (needs the reach kick): the attacker passes (KICK to the teammate) when not shooting, the teammate is
    # up, pass_gain_m closer to the opponent goal than the ball, no opponent within lane_m of the ball -> mate line,
    # the attacker within kick_reach and behind the ball for that line (kick_behind_deg), the ball slower than ball_still
    passing: bool = False
    pass_gain_m: float = 0.4
    lane_m: float = 0.25


# hier-*kick2 variants need the option layer's reach kick (SkillCfg.kick_mode = "reach"; gpu_play / train / bc pick it
# from "kick2" in the spec). ball_still 0.35 = the reach kick's trained rolling balls.
HIER_VARIANTS = {
    "hier": HierCfg(),
    "hier-kick": HierCfg(dribble=False),
    "hier-dribble": HierCfg(kick=False),
    "hier-kick2": HierCfg(ball_still=0.35),
    "hier-dyn": HierCfg(kick=False, dyn=True),
    "hier-dyn-kick2": HierCfg(dyn=True, ball_still=0.35),
    "hier-dyn-kick2-pass": HierCfg(dyn=True, passing=True, ball_still=0.35),
}


def needs_reach_kick(spec: str) -> bool:
    return spec.startswith("hier") and "kick2" in spec.partition(":")[0]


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
    if cfg.passing:            # a running approach is a shot only if it aims at the goal centre (else it is a pass)
        tg_w = layer.target[:, ids][ar, att]
        lining_shot = lining & (torch.linalg.norm((tg_w if team == 0 else -tg_w)
                                                  - torch.tensor([pitch.L2, 0.0], device=dev), dim=-1) < 1e-3)
    else:
        lining_shot = lining
    shoot = (cfg.kick & (d_goal < cfg.shoot_range) & (ang < math.radians(cfg.shoot_angle_deg))
             & (d_att < cfg.kick_reach) & behind & (torch.linalg.norm(bv, dim=-1) < cfg.ball_still)) | (cfg.kick & lining_shot)
    rel = b - p
    c, sn = torch.cos(y), torch.sin(y)
    rx, ry = c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]
    drib = cfg.dribble & (rx > 0.0) & (rx < cfg.dribble_x) & (ry.abs() < cfg.dribble_y)
    u = _push_direction_t(b, pitch)
    opt_att = torch.where(shoot, O.OPT_KICK, torch.where(drib, O.OPT_DRIBBLE, O.OPT_WALK))
    tgt_att = torch.where(shoot[:, None], goal.expand(Wn, 2), b + cfg.dribble_lookahead * u)
    if cfg.passing and npt >= 2:
        opt_att, tgt_att = _pass_rule(s, ids, att, b, bv, p, shoot, lining, layer, team, pitch, cfg, opt_att, tgt_att)
    opts = torch.full((Wn, npt), O.OPT_WALK, dtype=torch.long, device=dev)
    opts[ar, att] = opt_att
    tgts = torch.zeros(Wn, npt, 2, device=dev)
    tgts[ar, att] = tgt_att
    if cfg.dyn and npt >= 2:
        acts = _dyn_second(s, ids, att, b, layer, team, pitch, cfg, acts)
    if team == 1:                                            # team frame -> world (180 deg rotation)
        tgts = -tgts
    return acts, opts, tgts


def _layer_buf(layer, name, shape, dtype, dev):
    buf = getattr(layer, name, None)
    if buf is None:
        buf = torch.zeros(shape, dtype=dtype, device=dev)
        setattr(layer, name, buf)
        hooks = getattr(layer, "_reset_hooks", None)
        if hooks is not None:
            def _zero(ids, b=buf):
                b[ids] = 0
            hooks.append(_zero)
    return buf


def _second_robot(s, ids, att, pitch):
    """Local index of the scripted DEFENDER (scripted_team_t: the non-attacker closest to the own goal)."""
    pos = s["pos"]
    Wn = pos.shape[0]
    ar = torch.arange(Wn, device=pos.device)
    npt = len(ids)
    own = torch.tensor([-pitch.L2, 0.0], device=pos.device)
    d = torch.linalg.norm(pos[:, ids] - own, dim=-1)
    d[ar, att] = float("inf")
    return d.argmin(1)


def _dyn_second(s, ids, att, b, layer, team, pitch, cfg, acts):
    """hier-dyn: COVER / SUPPORT spot for the second robot (team frame), with role_hold_s hysteresis per robot."""
    from mjlab_microduck.football.gpu_env import goto_action_t
    pos, yaw, fallen = s["pos"], s["yaw"], s["fallen"]
    Wn, N = pos.shape[:2]
    npt = N // 2
    dev = pos.device
    ar = torch.arange(Wn, device=dev)
    sec = _second_robot(s, ids, att, pitch)
    gs = ids[sec]
    opp = torch.arange((1 - team) * npt, (2 - team) * npt, device=dev)
    d_att = torch.linalg.norm(pos[ar, ids[att]] - b, dim=-1)
    d_opp = (torch.linalg.norm(pos[:, opp] - b[:, None], dim=-1) + 10.0 * fallen[:, opp].float()).min(1).values
    want_cover = (b[:, 0] < 0.0) | (d_opp < d_att)
    tag = f"{abs(hash(cfg)) % 10 ** 8}_t{team}"    # own role state per (variant, team) (BC labels + hier-dyn self-play)
    mode = _layer_buf(layer, f"_dyn_cover_{tag}", (Wn, N), torch.bool, dev)  # per world robot: True = cover
    tin = _layer_buf(layer, f"_dyn_t_{tag}", (Wn, N), torch.float, dev)      # time the other mode has been wanted
    cur = mode[ar, gs]
    t_other = torch.where(want_cover != cur, tin[ar, gs] + 0.2, torch.zeros_like(tin[ar, gs]))
    flip = t_other >= cfg.role_hold_s
    cur = torch.where(flip, want_cover, cur)
    t_other = torch.where(flip, 0.0, t_other)
    mode[ar, gs] = cur
    tin[ar, gs] = t_other
    own = torch.tensor([-pitch.L2, 0.0], device=dev)
    goal = torch.tensor([pitch.L2, 0.0], device=dev)
    to_own = own - b
    cover = b + cfg.cover_m * to_own / (torch.linalg.norm(to_own, dim=-1, keepdim=True) + 1e-9)
    cover = torch.stack([cover[:, 0].clamp(-pitch.L2 + 0.15, pitch.L2 - 0.2), cover[:, 1]], -1)
    to_g = goal - b
    u = to_g / (torch.linalg.norm(to_g, dim=-1, keepdim=True) + 1e-9)
    side = -torch.sign(b[:, 1] + 1e-6)                                      # away from the nearer board
    sup = b + cfg.support_ahead_m * u
    sup = torch.stack([sup[:, 0], sup[:, 1] + cfg.support_side_m * side], -1)
    sup = torch.stack([sup[:, 0].clamp(-pitch.L2 + 0.3, pitch.L2 - 0.25), sup[:, 1].clamp(-pitch.W2 + 0.15, pitch.W2 - 0.15)], -1)
    tgt = torch.where(cur[:, None], cover, sup)
    keep = torch.arange(N, device=dev)[None] != gs[:, None]
    others = pos[keep].reshape(Wn, N - 1, 2)
    a2 = goto_action_t(pos[ar, gs], yaw[ar, gs], tgt, face=b, others=others)
    acts = acts.clone()
    acts[ar, sec] = a2
    return acts


def _pass_rule(s, ids, att, b, bv, p, shoot, lining, layer, team, pitch, cfg, opt_att, tgt_att):
    """Attacker passes (KICK with the teammate's position as the target) when not shooting and the pass is on.
    A running approach for a pass keeps passing (target refreshed to the mate's position)."""
    pos, fallen = s["pos"], s["fallen"]
    Wn, N = pos.shape[:2]
    npt = N // 2
    dev = pos.device
    ar = torch.arange(Wn, device=dev)
    sec = _second_robot(s, ids, att, pitch)
    m = pos[ar, ids[sec]]
    m_up = ~fallen[ar, ids[sec]]
    opp = torch.arange((1 - team) * npt, (2 - team) * npt, device=dev)
    lane = m - b
    L = torch.linalg.norm(lane, dim=-1).clamp(min=1e-6)
    u = lane / L[:, None]
    rel = pos[:, opp] - b[:, None]
    along = (rel * u[:, None]).sum(-1)
    perp = (rel[..., 0] * u[:, None, 1] - rel[..., 1] * u[:, None, 0]).abs()
    blocked = ((along > 0) & (along < L[:, None]) & (perp < cfg.lane_m) & ~fallen[:, opp]).any(1)
    d_att = torch.linalg.norm(b - p, dim=-1)
    behind = ((b - p) * lane).sum(-1) > math.cos(math.radians(cfg.kick_behind_deg)) * d_att * L
    gain = m[:, 0] - b[:, 0] > cfg.pass_gain_m
    slow = torch.linalg.norm(bv, dim=-1) < cfg.ball_still
    goal = torch.tensor([pitch.L2, 0.0], device=dev)
    # a running approach: is it a pass (its target is not the goal centre)? layer.target is WORLD frame
    tg_w = layer.target[:, ids][ar, att]
    tg = tg_w if team == 0 else -tg_w
    lining_pass = lining & (torch.linalg.norm(tg - goal, dim=-1) > 1e-3)
    pas = (~shoot & m_up & gain & ~blocked & (d_att < cfg.kick_reach) & behind & slow) | (lining_pass & m_up)
    opt_att = torch.where(pas, O.OPT_KICK, opt_att)
    tgt_att = torch.where(pas[:, None], m, tgt_att)
    return opt_att, tgt_att
