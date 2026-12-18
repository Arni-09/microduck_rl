"""Skills as options for the GPU football game: the body layer of the hierarchical team.

A team strategy (scripted now, learned later) no longer picks only one of the 12 walk
twists: every HL step (0.2 s) it asks each robot for an OPTION,

    WALK(twist)        the walker on one of the 12 game twists (the original game action)
    DRIBBLE(target)    DribbleDir@499 pushes the ball toward a world point
    KICK(target)       scripted line-up behind the ball, then kick B@999 aimed at a world point

and the OptionLayer below runs the options at 50 Hz on every robot of every world, each
robot with the low-level policy its option needs. The get-up policy stays automatic.

Option lifetime (SMDP semantics for a learned selector later):
  WALK, DRIBBLE    one HL step; re-requested every step (DRIBBLE also ends itself when the
                   ball gets away, reason `dribble_lost`).
  KICK             LINEUP -> SETTLE -> KICK -> RECOVER, then back to WALK. Only the line-up
                   can be cancelled (a WALK/DRIBBLE request, reason `interrupted`); once the
                   kick policy runs, the option is committed until it ends. It also ends
                   itself: line-up timeout, ball gone (> ball_gone_m from the robot), a fall.

Low-level observation per skill (legacy 61D -> 14 layout of every policy here, football/
walkers.py; only the 13D command block at 48:61 differs, [twist 3 | head 4 | body 6]):
  walker / get-up  [HL twist | 0 | 0] / [0 | 0 | 0]   (as the original game)
  DribbleDir       twist = BallDirectionCommand: speed * max(cos e, 0) * (cos e, sin e),
                   clip(e, +-1) with e = target heading - robot yaw; head = [ball x, ball y
                   (robot yaw frame, m), visible 1, age 0] (= its trained memory obs with the
                   ball always in view: true position, no camera model); body 0.
  kick B           twist 0; head = 0.25 * [ex, ey, 0.2 * aim, 0] (kick_aim_obs: ex, ey = ball
                   offset from the kick spot (0.105, -0.042) estimated at kick start with
                   1 cm noise and held, aim in rad +-15 deg); body 0.
The kick's aim input also corrects the kick's measured direction bias (kick_dir_offset_deg,
kick_dir_gain: ball direction ~ offset + gain * aim, fitted in this game, see skill_check.py).

Everything is (W, R) tensors; robots may run different walkers (walker_of), so a team on
Pollen's velstand can play a team on avgvx in the same world.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import walkers
from mjlab_microduck.football.physics import FALL_UP_Z

OPT_WALK, OPT_DRIBBLE, OPT_KICK = 0, 1, 2
OPTION_NAMES = ("walk", "dribble", "kick")
PH_WALK, PH_DRIBBLE, PH_LINEUP, PH_SETTLE, PH_KICK, PH_RECOVER = range(6)
PHASE_NAMES = ("walk", "dribble", "lineup", "settle", "kick", "recover")
CMD = walkers.CMD_SLICE            # 48:61
TWIST, HEAD = slice(48, 51), slice(51, 55)

# counters kept per robot (W, R); summed per team by stats()
STAT_KEYS = ("kick_requests", "kicks", "kicks_launched", "kicks_on_target", "kick_dir_err_sum",
             "kick_dir_err_sq", "kick_dir_within_10", "kick_speed_sum", "lineup_s_sum", "lineup_timeouts", "ball_gone",
             "fell_in_kick", "gate_refused", "interrupted", "dribble_starts", "dribble_steps", "dribble_lost",
             "fell_in_dribble", "kick_touches", "kick_no_touch", "kick_vstar_sum", "kick_launch_v_sum",
             "kick_launch_n", "kick_from_spot", "kick_kick_s_sum",
             "kick_turns", "turn_timeouts", "turn_left_reach", "turn_s_sum")


@dataclass(frozen=True)
class SkillCfg:
    dribble: str = "ckpts/dribble-dir-from-head750-s1/model_499.pt"
    kick: str = "ckpts/kick-aim-walkstart-from-kicksee499-s1/model_999.pt"
    dribble_speed: float = 0.2            # m/s, DribbleDir's trained 0.1-0.3 (exam: 0.2)
    dribble_lost_m: float = 0.5           # ball farther than this from the robot ends DRIBBLE
    # kick B (BallKickAim, microduck_ball_kick_env_cfg.py: SEE_NOMINAL, SEE_OBS_SCALE, AIM_GAIN)
    kick_spot: tuple = (0.105, -0.042)
    kick_obs_scale: float = 0.25
    kick_aim_gain: float = 0.2
    kick_est_std: float = 0.01            # m, the held ball estimate's noise (as trained)
    aim_max_deg: float = 15.0
    kick_dir_offset_deg: float = 2.4      # ball direction ~ offset + gain * aim input (relative to the trunk),
    kick_dir_gain: float = 0.75           # fitted in this game: skill_check.py kick-clean, 2026-12-12
    # line-up (pass_rally.py / lineup_exam.py controller, P + the walker's dead-zone floors)
    lineup_pos_m: float = 0.03
    lineup_yaw_deg: float = 8.0
    lineup_timeout_s: float = 6.0
    lineup_commit_s: float = 0.0          # > 0: keep LINEUP committed for this long before allowing cancellation
    settle_s: float = 0.3
    gate_pos_m: float = 0.05              # kick only if the ball is this close to the spot ...
    gate_yaw_deg: float = 20.0            # ... and the yaw within this of the aim (else line up again)
    kick_s: float = 4.5                   # min time in the kick policy, then hand back once upright
    kick_max_s: float = 8.0
    upright_deg: float = 10.0
    recover_s: float = 0.5                # stand on the walker after the kick
    ball_gone_m: float = 0.6
    launch_m: float = 0.25                # the kick "launched" the ball once it is this far from its start
    on_target_halfwidth: float = 0.3      # on target: the launch line passes within this of the target point
    # ---- reach kick (kick_mode "reach", 15 Dec): BallKickLaunch@200, kicks from where the ball is
    kick_mode: str = "lineup"             # "lineup" = kick B + scripted line-up (the 12 Dec game); "reach"
    kick2: str = "ckpts/kick-launch-from-reach499-s1/model_200.pt"
    # zone (ball centre from the trunk root, robot yaw frame, m) the kick starts from without an approach: the trained
    # box REACH_BOX x 0.07-0.28 / |y| 0.12, cut at x 0.25 (kick_reach_exam: touch >= 94% up to x 0.245)
    kick2_zone: tuple = (0.06, 0.25, -0.12, 0.12)
    # launch direction vs the trunk (deg) = off + gain * aim_in (deg) + per_cm * (ball y - spot y) cm, fitted on
    # launch@200's kick_reach_exam stand rows, seeds 0+1 (logs/diag/fit_kick2_map.py: rms resid 3.0 deg)
    kick2_off_deg: float = 3.2
    kick2_gain: float = 0.458
    kick2_per_cm: float = 3.86
    kick2_aim_max_deg: float = 30.0       # the trained aim range
    kick2_ok_deg: float = 8.0             # start from where the ball is if the map's residual (after the clip) <= this
    kick2_ball_max: float = 0.35          # m/s, trained rolling balls
    kick2_vstar: tuple = (0.6, 1.4)       # trained target launch speeds; shots at the goal use the max
    # pass: v* from the distance by the game's measured ball travel (skill_check kick2-clean, seed 0, open floor:
    # v* 0.6 / 1.0 / 1.4 -> launch 0.81 / 1.07 / 1.23 m/s -> travel 1.73 / 2.47 / 2.96 m), linear in between, clipped
    kick2_travel: tuple = ((0.6, 1.73), (1.0, 2.47), (1.4, 2.96))
    kick2_handback_s: float = 0.5         # hand back this long after the touch once upright (exam: ready ~0.45 s)
    kick2_notouch_s: float = 1.5          # no touch by then: give up (exam: touch <= 0.83 s on its far rows)
    kick2_recover_s: float = 0.1
    kick2_touch_dv: float = 0.15          # m/s ball velocity jump in one 50 Hz step = the touch (the task's latch)
    kick2_min_speed: float = 0.0          # > 0: the touch also needs the ball this fast after the jump (BallKickReposition
                                          # latch 0.45: a nudge while stepping up to the ball is not the kick)
    kick2_est_bias: tuple = (0.01, 0.01, 0.02, 0.02)    # ball estimate noise as trained (per kick / per step)
    kick2_est_noise: tuple = (0.003, 0.003, 0.03, 0.03)
    kick2_approach_spot: tuple = (0.105, -0.042)        # approach puts the ball here, facing aim - off
    # ---- turn-then-kick (option A, card t_e3797640): with the ball in the kick zone, the walker first pivots ABOUT the
    # ball (heading turns, ball held near kick2_approach_spot in the robot frame, so the reflex direction turns with the
    # heading) until the map's predicted residual (kick2_plan) is <= kick2_turn_tol_deg, then the reach kick fires with
    # the remaining aim. Timeout -> kick now with the clipped aim. Ball leaves the zone while turning -> the normal
    # approach (lineup_twist, kick at kick2_ok_deg), at most once per request. Applies to every reach-kick robot.
    kick2_turn: bool = False
    kick2_turn_tol_deg: float = 10.0
    kick2_turn_timeout_s: float = 1.0
    kick2_turn_w: float = 0.8             # rad/s max pivot rate (walker floor WZ_MIN 0.3); 0.8 * 0.15 m = the 0.12 m/s
                                          # side step the walker does at its VY_MIN floor
    kick2_turn_kp: float = 1.0            # m/s per m: drift the ball toward kick2_approach_spot while pivoting
    kick2_oracle_aim: bool = False        # eval-only ceiling probe: redirect ball velocity to kick_aim on launch
    kick2_live_aim: bool = False          # update aim_in from _wrap(kick_aim - yaw) until touch (matches live_aim=True)


def skill_cfg_with(cfg: SkillCfg, spec: str | None) -> SkillCfg:
    """cfg with 'key=val,key=val' overrides (gpu_play / skill_check --skill), each val cast to the field's type."""
    import dataclasses
    if not spec:
        return cfg
    kw = {}
    for item in spec.split(","):
        k, v = item.split("=", 1)
        k = k.strip()
        cur = getattr(cfg, k)          # AttributeError on a typo
        kw[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
    return dataclasses.replace(cfg, **kw)


def _wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def kick2_plan(c: SkillCfg, bx, by, yaw_err):
    """Aim input (deg, clipped) and the predicted residual direction error (deg, + = the aim is LEFT of where the kick
    goes) of a reach kick started now: launch dir vs the trunk ~ off + gain * aim + per_cm * (ball y - spot y) cm
    (SkillCfg, fitted on launch@200's exam stand rows). bx unused (the map has no x term)."""
    D = torch.rad2deg(yaw_err)
    nat = c.kick2_off_deg + c.kick2_per_cm * (by - c.kick2_approach_spot[1]) * 100.0
    a = ((D - nat) / c.kick2_gain).clamp(-c.kick2_aim_max_deg, c.kick2_aim_max_deg)
    return a, D - (nat + c.kick2_gain * a)


def turn_twist(c: SkillCfg, bx, by, resid_deg):
    """Walker twist (..., 3) of the turn-then-kick pivot: yaw rate toward a zero residual (+ resid -> turn left), body
    velocity of a rotation about the ball (vx = w by, vy = -w bx: the ball stays put in the robot frame, so the world
    launch direction turns with the heading) + a P drift of the ball toward kick2_approach_spot, with the scripted
    controllers' walker dead-zone floors (walk_cmd)."""
    sx, sy = c.kick2_approach_spot
    r = torch.deg2rad(resid_deg)
    w = torch.clamp(2.0 * r, -c.kick2_turn_w, c.kick2_turn_w)
    w = torch.where(resid_deg.abs() > c.kick2_turn_tol_deg, torch.sign(w) * torch.clamp(w.abs(), min=WZ_MIN), w)
    vx = w * by + c.kick2_turn_kp * (bx - sx)
    vy = -w * bx + c.kick2_turn_kp * (by - sy)
    vx = vx.clamp(-0.1, V_MAX)
    vy = vy.clamp(-VY_MIN, VY_MIN)
    vx = torch.where(vx.abs() > 0.04, torch.sign(vx) * torch.clamp(vx.abs(), min=VX_MIN), 0.0)
    vy = torch.where(vy.abs() > 0.04, torch.sign(vy) * torch.clamp(vy.abs(), min=VY_MIN), 0.0)
    return torch.stack([vx, vy, w], -1)


def _yaw_of(qpos, fq, dev):
    quat = qpos[:, fq[:, None] + torch.arange(3, 7, device=dev)]
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# line-up controller constants (pass_rally.py); VY_MIN = 0.12 is the walker dead-zone floor
# (0.08 deadlocked in pass_rally.py), and VY_MAX = 0.15 >= VY_MIN keeps lateral P-scaling above it.
R_ORBIT, V_MAX, VY_MAX, W_MAX = 0.25, 0.25, 0.15, 0.6
VX_MIN, VY_MIN, WZ_MIN = 0.12, 0.12, 0.3


def walk_cmd(p, yaw, wpt, face):
    """pass_rally.walk_cmd on (..., 2) / (...) tensors: drive to wpt, turn to `face`."""
    d = wpt - p
    e_yaw = _wrap(face - yaw)
    c, s = torch.cos(yaw), torch.sin(yaw)
    dbx = c * d[..., 0] + s * d[..., 1]
    dby = -s * d[..., 0] + c * d[..., 1]
    vx = torch.clamp(1.5 * dbx, -0.1, V_MAX) * torch.clamp(1 - e_yaw.abs() / 1.2, min=0)
    vy = torch.clamp(1.5 * dby, -VY_MAX, VY_MAX)
    wz = torch.clamp(2.0 * e_yaw, -W_MAX, W_MAX)
    vx = torch.where(dbx.abs() > 0.008, torch.sign(vx) * torch.clamp(vx.abs(), min=VX_MIN), 0.0)
    vy = torch.where(dby.abs() > 0.008, torch.sign(vy) * torch.clamp(vy.abs(), min=VY_MIN), 0.0)
    wz = torch.where(e_yaw.abs() > math.radians(3), torch.sign(wz) * torch.clamp(wz.abs(), min=WZ_MIN), 0.0)
    return torch.stack([vx, vy, wz], -1)


def lineup_twist(p, yaw, b, aim, spot):
    """pass_rally's LINEUP: approach the kick spot from behind the ball (orbit round it otherwise),
    face `aim`. p (..., 2), yaw (...), b (..., 2) ball, aim (...) world kick direction."""
    sx, sy = spot
    gx, gy = torch.cos(aim), torch.sin(aim)
    goal = torch.stack([b[..., 0] - (gx * sx - gy * sy), b[..., 1] - (gy * sx + gx * sy)], -1)
    rel = p - b
    xr, yr = rel[..., 0] * gx + rel[..., 1] * gy, -rel[..., 0] * gy + rel[..., 1] * gx
    behind = ((xr < -0.12) & (yr.abs() < 0.08 + 0.4 * (-xr - 0.12))) | ((xr < -0.03) & (yr.abs() < 0.08))
    phi = torch.atan2(yr, xr)
    side = torch.where(yr >= 0, 1.0, -1.0)
    r_w = torch.clamp(torch.linalg.norm(rel, dim=-1), min=R_ORBIT)
    ang = phi + 0.6 * side
    orb = torch.stack([b[..., 0] + r_w * (gx * torch.cos(ang) - gy * torch.sin(ang)),
                       b[..., 1] + r_w * (gy * torch.cos(ang) + gx * torch.sin(ang))], -1)
    wpt = torch.where(behind[..., None], goal, orb)
    near = torch.linalg.norm(goal - p, dim=-1) < 0.12
    d = wpt - p
    face = torch.where(near, aim, torch.atan2(d[..., 1], d[..., 0]))
    return walk_cmd(p, yaw, wpt, face)


class OptionLayer:
    """Per-robot option executor, installed as GpuFootballPhysics.option_layer.

    walker_names: list of football/walkers.py specs; walker_of (W, R) long picks one per robot
    (default: all robots on walker_names[0])."""

    def __init__(self, ph, cfg: SkillCfg = SkillCfg(), walker_names=("avgvx",), walker_of=None, seed=0):
        self.cfg = cfg
        dev = self.dev = ph.device
        W, R = self.W, self.R = ph.W, ph.n
        self.pitch = ph.cfg.pitch
        self.specs = [walkers.resolve_walker(w) for w in walker_names]
        self.walk_pols = [walkers.load_policy(s.walk).to(dev) for s in self.specs]
        gcache = {}
        self.getup_pols = []
        for s in self.specs:
            if s.getup and s.getup not in gcache:
                gcache[s.getup] = walkers.load_policy(s.getup).to(dev)
            self.getup_pols.append(gcache.get(s.getup))
        self.dribble = walkers.load_policy(cfg.dribble).to(dev)
        self.kick = walkers.load_policy(cfg.kick).to(dev)
        # kick_mode "mixed": per-robot choice (reach_of (W, R) bool, True = reach kick), e.g. a reach-kick team
        # against a kick-B team in one game; "reach" / "lineup" = every robot.
        assert cfg.kick_mode in ("lineup", "reach", "mixed"), cfg.kick_mode
        self.reach = cfg.kick_mode != "lineup"
        self.reach_of = torch.full((W, R), cfg.kick_mode == "reach", dtype=torch.bool, device=dev)
        self.lineup_any = cfg.kick_mode != "reach"
        if self.reach:
            self.kick2 = walkers.load_policy(cfg.kick2).to(dev)
            self.k2_touched = torch.zeros(W, R, dtype=torch.bool, device=dev)
            self.k2_t_touch = torch.zeros(W, R, device=dev)
            self.k2_hold = torch.zeros(W, R, 4, device=dev)       # ball estimate (x - spot, y - spot, vx, vy) yaw frame
            self.k2_bias = torch.zeros(W, R, 4, device=dev)
            self.k2_vstar = torch.ones(W, R, device=dev)
            self.k2_launch_done = torch.zeros(W, R, dtype=torch.bool, device=dev)
            self.k2_prev_bv = torch.zeros(W, 2, device=dev)
            self.k2_t_turn = torch.zeros(W, R, device=dev)        # time spent pivoting in this kick request
            self.k2_fellback = torch.zeros(W, R, dtype=torch.bool, device=dev)   # ball left the zone mid-turn
            self.k2_turning = torch.zeros(W, R, dtype=torch.bool, device=dev)
            self._k2_est_bias = torch.tensor(cfg.kick2_est_bias, dtype=torch.float32, device=dev)
            self._k2_est_noise = torch.tensor(cfg.kick2_est_noise, dtype=torch.float32, device=dev)
        self._fq_xy = ph._fq_xy if hasattr(ph, "_fq_xy") else ph.fq[:, None] + torch.arange(2, device=dev)
        self._fq_quat = ph._fq_quat if hasattr(ph, "_fq_quat") else ph.fq[:, None] + torch.arange(3, 7, device=dev)
        self.walker_of = (torch.zeros(W, R, dtype=torch.long, device=dev) if walker_of is None
                          else walker_of.to(dev).long())
        self.gen = torch.Generator(device=dev)       # own stream: the physics' RNG use stays unchanged
        self.gen.manual_seed(seed + 12345)
        self.phase = torch.zeros(W, R, dtype=torch.long, device=dev)
        self.t_phase = torch.zeros(W, R, device=dev)
        self.t_lineup = torch.zeros(W, R, device=dev)   # line-up start -> kick start
        self.target = torch.zeros(W, R, 2, device=dev)
        self.kick_est = torch.zeros(W, R, 2, device=dev)
        self.aim_in = torch.zeros(W, R, device=dev)
        self.kick_from = torch.zeros(W, R, 2, device=dev)   # ball position at kick start
        self.kick_aim = torch.zeros(W, R, device=dev)       # world aim at kick start
        self.launched = torch.zeros(W, R, dtype=torch.bool, device=dev)
        self.peak_speed = torch.zeros(W, R, device=dev)
        self.now = torch.zeros(W, device=dev)
        self.last_launch_t = torch.full((W, 2), -1e9, device=dev)   # per world, per team (robot // npt)
        self.last_launch_t_at_reset = torch.full((W, 2), -1e9, device=dev)
        self.stats_t = {k: torch.zeros(W, R, device=dev) for k in STAT_KEYS}
        self.phase_steps = torch.zeros(W, R, len(PHASE_NAMES), device=dev)
        self.npt = R // 2
        self.ph = ph
        self._reset_hooks = []

    # ---------------------------------------------------------------- HL interface
    def reset(self, ids):
        """World reset (kickoff after a goal / new match): every robot back to WALK."""
        self.phase[ids] = PH_WALK
        self.t_phase[ids] = 0.0
        self.t_lineup[ids] = 0.0
        self.target[ids] = 0.0
        self.launched[ids] = False
        self.last_launch_t_at_reset[ids] = self.last_launch_t[ids]
        self.last_launch_t[ids] = -1e9
        if self.reach:
            self.k2_prev_bv[ids] = 0.0
            self.k2_touched[ids] = False
            self.k2_t_touch[ids] = 0.0
            self.k2_launch_done[ids] = False
            self.k2_t_turn[ids] = 0.0
            self.k2_fellback[ids] = False
            self.k2_turning[ids] = False
        for fn in self._reset_hooks:
            fn(ids)

    def reset_stats(self):
        for v in self.stats_t.values():
            v.zero_()
        self.phase_steps.zero_()
        self.now.zero_()
        self.last_launch_t.fill_(-1e9)
        self.last_launch_t_at_reset.fill_(-1e9)

    def request(self, option, target=None):
        """option (W, R) long OPT_*, target (W, R, 2) world point for DRIBBLE / KICK. Called once per HL
        step before GpuFootballEnv.step (the WALK twist goes through step()'s actions as before)."""
        if target is None:
            target = torch.zeros(self.W, self.R, 2, device=self.dev)
        ph = self.phase
        free = (ph == PH_WALK) | (ph == PH_DRIBBLE)
        cancel = (ph == PH_LINEUP) & (option != OPT_KICK) & ~self.committed()
        self.stats_t["interrupted"] += cancel.float()
        st = free | cancel
        new = torch.where(option == OPT_DRIBBLE, PH_DRIBBLE, torch.where(option == OPT_KICK, PH_LINEUP, PH_WALK))
        start_dr = st & (new == PH_DRIBBLE) & (ph != PH_DRIBBLE)
        start_k = st & (new == PH_LINEUP)
        self.stats_t["dribble_starts"] += start_dr.float()
        self.stats_t["kick_requests"] += start_k.float()
        self.t_phase = torch.where(st & (new != ph), 0.0, self.t_phase)
        self.t_lineup = torch.where(start_k, 0.0, self.t_lineup)
        if self.reach:
            self.k2_t_turn = torch.where(start_k, 0.0, self.k2_t_turn)
            self.k2_fellback = torch.where(start_k, False, self.k2_fellback)
        self.phase = torch.where(st, new, ph)
        upd = st | ((ph == PH_LINEUP) & (option == OPT_KICK))     # a line-up may re-aim; a running kick may not
        self.target = torch.where(upd[..., None], target, self.target)

    def committed(self):
        """(W, R) bool: robots whose option can't be changed now (settle / kick / recover, or early lineup)."""
        c = self.phase >= PH_SETTLE
        if self.cfg.lineup_commit_s > 0:
            c = c | ((self.phase == PH_LINEUP) & (self.t_lineup < self.cfg.lineup_commit_s))
        return c

    def option_obs(self, t_norm: float = 8.0):
        """(W, R, 7) the option state a learned selector observes: phase one-hot (6, PHASE_NAMES) + time
        in the current phase / t_norm, clipped to 1 (a robot that keeps walking never resets t_phase)."""
        oh = torch.nn.functional.one_hot(self.phase, len(PHASE_NAMES)).float()
        return torch.cat([oh, (self.t_phase / t_norm).clamp(0.0, 1.0)[..., None]], -1)

    def stats(self):
        """Per world, per team (W, 2) sums of every counter + steps per phase."""
        out = {k: v.reshape(self.W, 2, self.npt).sum(-1) for k, v in self.stats_t.items()}
        ps = self.phase_steps.reshape(self.W, 2, self.npt, -1).sum(2)
        for i, n in enumerate(PHASE_NAMES):
            out[f"steps_{n}"] = ps[..., i]
        return out

    # ---------------------------------------------------------------- 50 Hz
    def _lineup_transitions(self, ph, ph_, t, new, ex, ey, bdist, aim, yaw_err, bb, tilt, fallen):
        """kick_mode 'lineup' (kick B, 12 Dec game): LINEUP -> SETTLE -> gate -> KICK -> RECOVER."""
        c, S = self.cfg, self.stats_t
        # -- line-up / settle: aborts
        in_lu = (ph_ == PH_LINEUP) | (ph_ == PH_SETTLE)
        gone = in_lu & (bdist > c.ball_gone_m)
        fell = in_lu & (ph.recovering | fallen)
        tout = (ph_ == PH_LINEUP) & (self.t_lineup > c.lineup_timeout_s) & ~gone & ~fell
        S["ball_gone"] += gone.float()
        S["fell_in_kick"] += fell.float()
        S["lineup_timeouts"] += tout.float()
        new = torch.where(gone | fell | tout, PH_WALK, new)
        # -- line-up arrived -> settle
        arrived = (ph_ == PH_LINEUP) & ~(gone | fell | tout) & (torch.hypot(ex, ey) < c.lineup_pos_m) & \
            (yaw_err.abs() < math.radians(c.lineup_yaw_deg))
        new = torch.where(arrived, PH_SETTLE, new)
        # -- settle done -> gate -> kick (or line up again)
        sdone = (ph_ == PH_SETTLE) & ~(gone | fell) & (t > c.settle_s)
        ok = (torch.hypot(ex, ey) < c.gate_pos_m) & (yaw_err.abs() < math.radians(c.gate_yaw_deg))
        S["gate_refused"] += (sdone & ~ok).float()
        new = torch.where(sdone & ~ok, PH_LINEUP, new)
        go = sdone & ok
        noise = torch.randn(self.W, self.R, 2, generator=self.gen, device=self.dev) * c.kick_est_std
        self.kick_est = torch.where(go[..., None], torch.stack([ex, ey], -1) + noise, self.kick_est)
        amax = math.radians(c.aim_max_deg)
        a_in = ((yaw_err - math.radians(c.kick_dir_offset_deg)) / c.kick_dir_gain).clamp(-amax, amax)
        self.aim_in = torch.where(go, a_in, self.aim_in)
        self.kick_from = torch.where(go[..., None], bb, self.kick_from)
        self.kick_aim = torch.where(go, aim, self.kick_aim)
        self.launched = torch.where(go, False, self.launched)
        self.peak_speed = torch.where(go, 0.0, self.peak_speed)
        S["kicks"] += go.float()
        S["lineup_s_sum"] += torch.where(go, self.t_lineup, 0.0)
        new = torch.where(go, PH_KICK, new)
        # -- kick -> recover
        kend = (ph_ == PH_KICK) & (((t > c.kick_s) & (tilt < c.upright_deg)) | (t > c.kick_max_s) | fallen)
        S["fell_in_kick"] += ((ph_ == PH_KICK) & fallen).float()
        new = torch.where(kend, PH_RECOVER, new)
        new = torch.where((ph_ == PH_RECOVER) & ((t > c.recover_s) | fallen), PH_WALK, new)
        return new

    def _vstar_for(self, bb):
        """Target launch speed per robot: a shot (target = a goal centre) at the max, a pass from the distance."""
        c = self.cfg
        L2 = self.pitch.L2
        tg = self.target
        at_goal = ((tg[..., 1].abs() < 1e-3) & ((tg[..., 0].abs() - L2).abs() < 1e-3))
        d = torch.linalg.norm(tg - bb, dim=-1)
        (v0, d0), (v1, d1), (v2, d2) = c.kick2_travel
        v = torch.where(d < d1, v0 + (d - d0) / (d1 - d0) * (v1 - v0), v1 + (d - d1) / (d2 - d1) * (v2 - v1))
        v = v.clamp(c.kick2_vstar[0], c.kick2_vstar[1])
        return torch.where(at_goal, c.kick2_vstar[1], v)

    def kick2_plan(self, bx, by, yaw_err):
        return kick2_plan(self.cfg, bx, by, yaw_err)

    def _reach_transitions(self, ph, ph_, t, new, bx, by, bdist, aim, yaw_err, bb, bv, tilt, fallen):
        """kick_mode 'reach': LINEUP = a short approach, left as soon as the ball is in the kick zone with a reachable
        aim (kick2_plan residual <= kick2_ok_deg) and slow enough; KICK = the reach kick (live ball estimate until the
        touch, then frozen, as trained); hand back kick2_handback_s after the touch once upright."""
        c, S = self.cfg, self.stats_t
        ap = ph_ == PH_LINEUP
        gone = ap & (bdist > c.ball_gone_m)
        fell = ap & (ph.recovering | fallen)
        tout = ap & (t > c.lineup_timeout_s) & ~gone & ~fell
        S["ball_gone"] += gone.float()
        S["fell_in_kick"] += fell.float()
        S["lineup_timeouts"] += tout.float()
        new = torch.where(gone | fell | tout, PH_WALK, new)
        zx0, zx1, zy0, zy1 = c.kick2_zone
        inz = (bx >= zx0) & (bx <= zx1) & (by >= zy0) & (by <= zy1)
        bspd = torch.linalg.norm(bv, dim=-1)[:, None]
        a_deg, resid = self.kick2_plan(bx, by, yaw_err)
        slow = bspd <= c.kick2_ball_max
        live_ap = ap & ~(gone | fell | tout)
        if c.kick2_turn:      # turn-then-kick: pivot while the ball is in the zone, kick at tol (or the timeout)
            turn = live_ap & inz & ~self.k2_fellback
            left = live_ap & ~inz & ~self.k2_fellback & (self.k2_t_turn > 0)
            self.k2_fellback |= left
            S["turn_left_reach"] += left.float()
            S["kick_turns"] += (turn & (self.k2_t_turn == 0)).float()
            t_out = turn & (self.k2_t_turn >= c.kick2_turn_timeout_s)
            go_t = turn & slow & ((resid.abs() <= c.kick2_turn_tol_deg) | t_out)
            S["turn_timeouts"] += (go_t & (resid.abs() > c.kick2_turn_tol_deg)).float()
            S["turn_s_sum"] += torch.where(go_t, self.k2_t_turn, 0.0)
            go_a = live_ap & self.k2_fellback & inz & slow & (resid.abs() <= c.kick2_ok_deg)
            go = go_t | go_a
            self.k2_turning = turn & ~go
            self.k2_t_turn = torch.where(turn, self.k2_t_turn + 0.02, self.k2_t_turn)
        else:
            go = live_ap & inz & slow & (resid.abs() <= c.kick2_ok_deg)
        self.aim_in = torch.where(go, yaw_err if c.kick2_live_aim else torch.deg2rad(a_deg), self.aim_in)
        self.kick_from = torch.where(go[..., None], bb, self.kick_from)
        self.kick_aim = torch.where(go, aim, self.kick_aim)
        self.launched = torch.where(go, False, self.launched)
        self.peak_speed = torch.where(go, 0.0, self.peak_speed)
        vs = self._vstar_for(bb)
        self.k2_vstar = torch.where(go, vs, self.k2_vstar)
        self.k2_touched = torch.where(go, False, self.k2_touched)
        self.k2_launch_done = torch.where(go, False, self.k2_launch_done)
        bias = torch.randn(self.W, self.R, 4, generator=self.gen, device=self.dev) * self._k2_est_bias
        self.k2_bias = torch.where(go[..., None], bias, self.k2_bias)
        S["kicks"] += go.float()
        S["lineup_s_sum"] += torch.where(go, self.t_lineup, 0.0)
        S["kick_from_spot"] += (go & (self.t_lineup < 0.03)).float()      # started without any approach step
        S["kick_vstar_sum"] += torch.where(go, vs, 0.0)
        new = torch.where(go, PH_KICK, new)
        # -- the kick: touch, launch speed, hand back
        kk = ph_ == PH_KICK
        jump = torch.linalg.norm(bv - self.k2_prev_bv, dim=-1)[:, None] > c.kick2_touch_dv
        if c.kick2_min_speed > 0:
            jump = jump & (torch.linalg.norm(bv, dim=-1)[:, None] >= c.kick2_min_speed)
        newt = kk & ~self.k2_touched & jump & (bdist < 0.4)
        self.k2_touched |= newt
        self.k2_t_touch = torch.where(newt, t, self.k2_t_touch)
        S["kick_touches"] += newt.float()
        since = t - self.k2_t_touch
        lt = kk & self.k2_touched & ~self.k2_launch_done & (since >= 0.2 - 1e-6)
        ka = torch.stack([torch.cos(self.kick_aim), torch.sin(self.kick_aim)], -1)
        fwd = (bv[:, None] * ka).sum(-1)
        S["kick_launch_v_sum"] += torch.where(lt, fwd, 0.0)
        S["kick_launch_n"] += lt.float()
        self.k2_launch_done |= lt
        notouch = kk & ~self.k2_touched & (t > c.kick2_notouch_s)
        kend = kk & ((self.k2_touched & (since >= c.kick2_handback_s) & (tilt < c.upright_deg)) | fallen | notouch
                     | (t > c.kick_max_s))
        S["kick_no_touch"] += notouch.float()
        S["fell_in_kick"] += (kk & fallen).float()
        S["kick_kick_s_sum"] += torch.where(kend, t, 0.0)
        new = torch.where(kend, PH_RECOVER, new)
        new = torch.where((ph_ == PH_RECOVER) & ((t > c.kick2_recover_s) | fallen), PH_WALK, new)
        self.k2_prev_bv = bv.clone()
        return new

    def _robot_state(self, ph):
        pos = ph.qpos[:, self._fq_xy]
        quat = ph.qpos[:, self._fq_quat]
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        b = ph.ball_xy()
        bv = ph.qvel[:, ph.ball_v:ph.ball_v + 2]
        return pos, yaw, b, bv

    def act(self, ph, obs):
        c = self.cfg
        dt = 0.02
        pos, yaw, b, bv = self._robot_state(ph)
        bb = b[:, None].expand(-1, self.R, -1)
        up = -obs[..., 5]
        tilt = torch.rad2deg(torch.acos(up.clamp(-1, 1)))
        fallen = up < FALL_UP_Z
        rel_w = bb - pos
        cy, sy_ = torch.cos(yaw), torch.sin(yaw)
        bx = cy * rel_w[..., 0] + sy_ * rel_w[..., 1]                      # ball in the robot yaw frame
        by = -sy_ * rel_w[..., 0] + cy * rel_w[..., 1]
        bdist = torch.linalg.norm(rel_w, dim=-1)
        tgt_d = self.target - bb
        aim = torch.atan2(tgt_d[..., 1], tgt_d[..., 0])                      # world direction ball -> target
        ex, ey = bx - c.kick_spot[0], by - c.kick_spot[1]
        yaw_err = _wrap(aim - yaw)
        S = self.stats_t
        ph_ = self.phase
        t = self.t_phase + dt
        new = ph_.clone()

        if self.reach:      # robots on the other kick see phase -1 (no transition fires for them)
            ph_r = ph_ if not self.lineup_any else torch.where(self.reach_of, ph_, -1)
            new = self._reach_transitions(ph, ph_r, t, new, bx, by, bdist, aim, yaw_err, bb, bv, tilt, fallen)
        if self.lineup_any:
            ph_l = ph_ if not self.reach else torch.where(self.reach_of, -1, ph_)
            new = self._lineup_transitions(ph, ph_l, t, new, ex, ey, bdist, aim, yaw_err, bb, tilt, fallen)
        # -- launch tracking (kick + recover)
        track = ((ph_ == PH_KICK) | (ph_ == PH_RECOVER)) & ~self.launched
        bspd = torch.linalg.norm(bv, dim=-1)[:, None].expand(-1, self.R)
        self.peak_speed = torch.where((ph_ == PH_KICK) | (ph_ == PH_RECOVER),
                                      torch.maximum(self.peak_speed, bspd), self.peak_speed)
        disp = bb - self.kick_from
        dl = torch.linalg.norm(disp, dim=-1)
        launch = track & (dl > c.launch_m)
        ang = torch.atan2(disp[..., 1], disp[..., 0])
        derr = torch.rad2deg(_wrap(ang - self.kick_aim))
        # on target: the launch line passes within on_target_halfwidth of the target point
        tv = self.target - self.kick_from
        along = (tv * disp).sum(-1) / dl.clamp(min=1e-6)
        perp = (tv[..., 0] * disp[..., 1] - tv[..., 1] * disp[..., 0]).abs() / dl.clamp(min=1e-6)
        on = launch & (along > 0) & (perp < c.on_target_halfwidth)
        S["kicks_launched"] += launch.float()
        S["kicks_on_target"] += on.float()
        S["kick_dir_err_sum"] += torch.where(launch, derr, 0.0)
        S["kick_dir_err_sq"] += torch.where(launch, derr ** 2, 0.0)
        S["kick_dir_within_10"] += (launch & (derr.abs() < 10.0)).float()
        S["kick_speed_sum"] += torch.where(launch, self.peak_speed, 0.0)
        self.launched |= launch
        if c.kick2_oracle_aim and launch.any():
            w_any = launch.any(-1)
            r_idx = launch.long().argmax(-1)
            spd = torch.linalg.norm(bv, dim=-1).clamp(min=1e-6)
            ka = self.kick_aim.gather(1, r_idx[:, None]).squeeze(1)
            v_new = torch.stack([spd * torch.cos(ka), spd * torch.sin(ka)], -1)
            ph.qvel[:, ph.ball_v:ph.ball_v + 2] = torch.where(w_any[:, None], v_new, bv)
        if self.R % 2 == 0:                        # a game (not the single-robot skill check)
            team_l = launch.reshape(self.W, 2, self.npt).any(-1)
            self.last_launch_t = torch.where(team_l, self.now[:, None], self.last_launch_t)
        # -- dribble ends itself when the ball gets away / on a fall
        dr = ph_ == PH_DRIBBLE
        lost = dr & (bdist > c.dribble_lost_m)
        dfell = dr & (ph.recovering | fallen)
        S["dribble_lost"] += lost.float()
        S["fell_in_dribble"] += dfell.float()
        S["dribble_steps"] += dr.float()
        new = torch.where(lost | dfell, PH_WALK, new)

        self.t_phase = torch.where(new != ph_, 0.0, t)
        self.t_lineup = self.t_lineup + dt
        self.phase = new
        self.now += dt
        self.phase_steps += torch.nn.functional.one_hot(new, len(PHASE_NAMES)).float()

        # -------------------------------------------------- command blocks + policies
        P = self.phase
        dr = P == PH_DRIBBLE
        kk_all = P == PH_KICK
        need_walk = ~(dr | kk_all)
        total_r = self.W * self.R
        o = obs.clone()
        o[..., CMD] = 0.0
        o[..., TWIST] = ph.twist                                             # WALK: the HL twist
        lu = P == PH_LINEUP
        lu_idx = lu.nonzero(as_tuple=True)
        if lu_idx[0].numel():
            p_l, y_l, b_l, aim_l = pos[lu_idx], yaw[lu_idx], bb[lu_idx], aim[lu_idx]
            if not self.reach:
                ltw = lineup_twist(p_l, y_l, b_l, aim_l, c.kick_spot)
            else:               # approach: ball on the spot, facing the aim minus the kick's natural offset
                ltw = lineup_twist(p_l, y_l, b_l, aim_l - math.radians(c.kick2_off_deg), c.kick2_approach_spot)
                if c.kick2_turn:    # pivot about the ball (turn-then-kick) instead while the ball is in the zone
                    bx_l, by_l = bx[lu_idx], by[lu_idx]
                    _, resid_now = self.kick2_plan(bx_l, by_l, yaw_err[lu_idx])
                    ltw = torch.where(self.k2_turning[lu_idx][..., None], turn_twist(c, bx_l, by_l, resid_now), ltw)
                if self.lineup_any:
                    ltw = torch.where(self.reach_of[lu_idx][..., None], ltw,
                                      lineup_twist(p_l, y_l, b_l, aim_l, c.kick_spot))
            o[lu_idx[0], lu_idx[1], 48:51] = ltw
        still = (P == PH_SETTLE) | (P == PH_RECOVER)
        o[..., TWIST] = torch.where(still[..., None], 0.0, o[..., TWIST])
        a = torch.zeros(self.W, self.R, 14, device=self.dev)
        for k, pol in enumerate(self.walk_pols):
            m = (self.walker_of == k) & need_walk
            idx = m.nonzero(as_tuple=True)
            kn = idx[0].numel()
            if kn == 0:
                continue
            guard_m = self.specs[k].board_guard_m
            if kn == total_r:
                ow = o
                if guard_m is not None:
                    ow = o.clone()
                    ow[..., TWIST] = ph.board_guard(o[..., TWIST], guard_m, pos=pos, c=cy, s=sy_)
                a = pol(ow)
            else:
                ow = o[idx]
                if guard_m is not None:
                    ow[:, TWIST] = ph.board_guard(ow[:, TWIST], guard_m, pos=pos[idx], c=cy[idx], s=sy_[idx])
                a[idx] = pol(ow)
        idx = dr.nonzero(as_tuple=True)
        kn = idx[0].numel()
        if kn:
            if kn == total_r:
                od = obs.clone()
                e = yaw_err                                                  # heading ball -> target vs robot yaw
                gov = c.dribble_speed * torch.cos(e).clamp(min=0.0)
                od[..., CMD] = 0.0
                od[..., 48], od[..., 49], od[..., 50] = gov * torch.cos(e), gov * torch.sin(e), e.clamp(-1.0, 1.0)
                od[..., 51], od[..., 52], od[..., 53] = bx, by, 1.0
                a = self.dribble(od)
            else:
                od = obs[idx]
                e = yaw_err[idx]
                gov = c.dribble_speed * torch.cos(e).clamp(min=0.0)
                od[:, CMD] = 0.0
                od[:, 48], od[:, 49], od[:, 50] = gov * torch.cos(e), gov * torch.sin(e), e.clamp(-1.0, 1.0)
                od[:, 51], od[:, 52], od[:, 53] = bx[idx], by[idx], 1.0
                a[idx] = self.dribble(od)
        if self.reach:      # reach kick: BallKickReach's command block (mdp.kick_reach_*_obs)
            kk = (kk_all & self.reach_of) if self.lineup_any else kk_all
            idx = kk.nonzero(as_tuple=True)
            kn = idx[0].numel()
            if kn:
                bvx = cy * bv[:, None, 0] + sy_ * bv[:, None, 1]             # ball velocity, robot yaw frame
                bvy = -sy_ * bv[:, None, 0] + cy * bv[:, None, 1]
                live = torch.stack([bx - c.kick2_approach_spot[0], by - c.kick2_approach_spot[1], bvx, bvy], -1)
                live = live + self.k2_bias + torch.randn(self.W, self.R, 4, generator=self.gen, device=self.dev) * \
                    self._k2_est_noise
                self.k2_hold = torch.where((kk & ~self.k2_touched)[..., None], live, self.k2_hold)
                if c.kick2_live_aim:
                    self.aim_in = torch.where(kk & ~self.k2_touched, _wrap(self.kick_aim - yaw), self.aim_in)
                if kn == total_r:
                    ok_ = obs.clone()
                    ok_[..., CMD] = 0.0
                    ok_[..., 51:53] = self.k2_hold[..., :2] * 0.25           # head slot x SEE_OBS_SCALE
                    ok_[..., 53] = self.aim_in * 0.2 * 0.25                  # aim x AIM_GAIN x SEE_OBS_SCALE
                    ok_[..., 55:57] = self.k2_hold[..., 2:4] * 0.033         # body slot: ball velocity, v*
                    ok_[..., 57] = (self.k2_vstar - 1.0) * 0.025
                    a = self.kick2(ok_)
                else:
                    ok_ = obs[idx]
                    h = self.k2_hold[idx]
                    ok_[:, CMD] = 0.0
                    ok_[:, 51:53] = h[:, :2] * 0.25
                    ok_[:, 53] = self.aim_in[idx] * 0.2 * 0.25
                    ok_[:, 55:57] = h[:, 2:4] * 0.033
                    ok_[:, 57] = (self.k2_vstar[idx] - 1.0) * 0.025
                    a[idx] = self.kick2(ok_)
        if self.lineup_any:
            kk = (kk_all & ~self.reach_of) if self.reach else kk_all
            idx = kk.nonzero(as_tuple=True)
            kn = idx[0].numel()
            if kn:
                if kn == total_r:
                    ok_ = obs.clone()
                    ok_[..., CMD] = 0.0
                    ok_[..., 51:53] = self.kick_est * c.kick_obs_scale
                    ok_[..., 53] = self.aim_in * c.kick_aim_gain * c.kick_obs_scale
                    a = self.kick(ok_)
                else:
                    ok_ = obs[idx]
                    ok_[:, CMD] = 0.0
                    ok_[:, 51:53] = self.kick_est[idx] * c.kick_obs_scale
                    ok_[:, 53] = self.aim_in[idx] * c.kick_aim_gain * c.kick_obs_scale
                    a[idx] = self.kick(ok_)

        # -------------------------------------------------- automatic get-up (not inside a running kick)
        any_rec = torch.zeros_like(ph.recovering)
        for k, (spec, gp) in enumerate(zip(self.specs, self.getup_pols)):
            sel = (self.walker_of == k) & ~kk_all
            if gp is None or not sel.any():
                continue
            if spec.getup_max_s is None:
                cos_on, cos_off = math.cos(math.radians(spec.getup_on_deg)), math.cos(math.radians(spec.getup_off_deg))
                ph.recovering = torch.where(sel, torch.where(ph.recovering, up < cos_off, up < cos_on), ph.recovering)
            else:
                a = ph._unstick_update(o, up, a, self.walk_pols[k], spec, sel)
            rk = sel & ph.recovering
            idx = rk.nonzero(as_tuple=True)
            kn = idx[0].numel()
            if kn:
                if kn == total_r:
                    og = obs.clone()
                    og[..., CMD] = 0.0
                    a = gp(og)
                else:
                    og = obs[idx]
                    og[:, CMD] = 0.0
                    a[idx] = gp(og)
            any_rec |= rk
        ph.recovering = any_rec                  # no get-up policy / inside a kick: never recovering
        ph.recover_steps += ph.recovering.float()
        return a
