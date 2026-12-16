#!/usr/bin/env python3
"""Skills inside the GPU football game, one robot per world: does each option do what its
single-robot exam says? (card t_c147b485, step 2)

  uv run scripts/football/game/skill_check.py kick-clean   [--reps 16] [--seed 0] [--offset 0 --gain 1]
  uv run scripts/football/game/skill_check.py kick-lineup  [--reps 256]
  uv run scripts/football/game/skill_check.py dribble      [--reps 16]
  uv run scripts/football/game/skill_check.py kick2-clean  [--reps 16] [--kick2 <ckpt>] [--json f]   (reach kick)

Game engine (football/gpu_physics.py + options.py): production model, mouth closed (-5 deg),
plastic gears, BAM + 15-30 ms command delay, ball mu_roll 0.002 (condim 6), open floor
(no boards), walker avgvx@299 + pollen-stand get-up.

kick-clean   = episodic_exam kick-aim rows: robot standing (0.5 s on the walker at twist 0),
               ball re-placed on the kick spot + (ex, ey), kick B with aim input; 5 s.
               Per row: launch direction vs the trunk heading (deg, at 0.25 m), peak ball speed,
               ball travel after 5 s (NOT the exam's: its ball has no rolling friction), falls,
               crouched end (tilt > 20 deg at 5 s). Prints the fit  dir = offset + gain * aim.
kick-lineup  = the KICK option end to end: ball at the origin, robot 0.3-0.6 m away at a random
               bearing and yaw, target 3 m along +x; 15 s. Line-up time, timeouts, gate refusals,
               launched kicks, direction error vs the target, falls.
dribble      = dribble_dir_exam rows (target 0/+-45/+-90/+-135/180 deg off the start heading, 0.2 m/s,
               15 s): ball speed along the target over the last 8 s, faces-in median, kept (< 1 m), falls.
GPU0 only.
"""
import argparse
import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import dataclasses  # noqa: E402

import torch  # noqa: E402

from mjlab_microduck.football import field as F  # noqa: E402
from mjlab_microduck.football import options as O  # noqa: E402
from mjlab_microduck.football.gpu_physics import GpuFootballPhysics, GpuPhysicsCfg  # noqa: E402

AIM_ROWS = [(0.0, 0.0, 0.0), (0.025, 0.0, 0.0), (-0.025, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, -0.02, 0.0),
            (0.0, 0.04, 0.0), (0.0, -0.04, 0.0), (0.02, 0.03, 0.0), (-0.02, -0.03, 0.0),
            (0.0, 0.0, 15.0), (0.0, 0.0, -15.0), (0.0, -0.04, 15.0), (0.0, 0.04, -15.0)]   # episodic_exam AIM_ROWS
DRIB_ROWS = [0, 45, -45, 90, -90, 135, -135, 180]


DEVICE = os.environ.get("SKILL_CHECK_DEVICE", "cuda:0")   # "cpu": warp on the CPU (deterministic, ~1 robot/world is fast)


def make(W, seed, walker, cfg):
    ph = GpuFootballPhysics(GpuPhysicsCfg(num_worlds=W, seed=seed, walker=walker, n_players=1, walls=False, device=DEVICE,
                                          pitch=F.Pitch(length=40.0, width=40.0, goal_w=0.6)))
    lay = O.OptionLayer(ph, cfg, walker_names=(walker,), seed=seed)
    ph.option_layer = lay
    return ph, lay


def robot_pose(ph):
    pos = ph.qpos[:, ph.fq[0]:ph.fq[0] + 2].clone()
    return pos, O._yaw_of(ph.qpos, ph.fq, ph.device)[:, 0]


def place_ball(ph, xy):
    b = ph.ball_q
    ph.qpos[:, b:b + 2] = xy
    ph.qpos[:, b + 2] = F.BALL_R
    ph.qpos[:, b + 3:b + 7] = torch.tensor([1.0, 0, 0, 0], device=ph.device)
    ph.qvel[:, ph.ball_v:ph.ball_v + 6] = 0.0


def tilt_deg(ph):
    return torch.rad2deg(torch.acos((-ph._ll_obs()[:, 0, 5]).clamp(-1, 1)))


def kick_clean(a, cfg):
    rows = AIM_ROWS
    W = len(rows) * a.reps
    ph, lay = make(W, a.seed, a.walker, cfg)
    dev = ph.device
    err = torch.tensor([r[:2] for r in rows], device=dev).repeat_interleave(a.reps, 0)
    aim = torch.tensor([math.radians(r[2]) for r in rows], device=dev).repeat_interleave(a.reps, 0)
    ids = torch.arange(W, device=dev)
    players = torch.zeros(W, 1, 3, device=dev)
    ph.reset(ids, players=players, ball=torch.full((W, 2), 5.0, device=dev))
    for _ in range(25):                                   # 0.5 s standing on the walker
        ph.ll_step()
    p, yaw = robot_pose(ph)
    c, s = torch.cos(yaw), torch.sin(yaw)
    rx, ry = cfg.kick_spot[0] + err[:, 0], cfg.kick_spot[1] + err[:, 1]
    b0 = p + torch.stack([c * rx - s * ry, s * rx + c * ry], 1)
    place_ball(ph, b0)
    lay.phase[:] = O.PH_KICK
    lay.t_phase[:] = 0.0
    lay.kick_est[:, 0] = err + torch.randn(W, 2, device=dev) * cfg.kick_est_std
    lay.aim_in[:, 0] = aim
    lay.kick_from[:, 0] = b0
    lay.kick_aim[:, 0] = yaw + aim
    lay.launched[:] = False
    lay.peak_speed[:] = 0.0
    fell = torch.zeros(W, dtype=torch.bool, device=dev)
    peak = torch.zeros(W, device=dev)
    ldir = torch.full((W,), float("nan"), device=dev)
    for _ in range(250):                                  # 5 s
        ph.ll_step()
        bxy = ph.ball_xy()
        peak = torch.maximum(peak, torch.linalg.norm(ph.qvel[:, ph.ball_v:ph.ball_v + 2], dim=-1))
        d = bxy - b0
        new = torch.isnan(ldir) & (torch.linalg.norm(d, dim=-1) > cfg.launch_m)
        ldir = torch.where(new, torch.rad2deg(O._wrap(torch.atan2(d[:, 1], d[:, 0]) - yaw)), ldir)
        fell |= tilt_deg(ph) > 60
        lay.phase[:] = torch.where(lay.phase == O.PH_RECOVER, O.PH_WALK, lay.phase)   # stand after the kick
    travel = torch.linalg.norm(ph.ball_xy() - b0, dim=-1)
    crouch = tilt_deg(ph) > 20
    print(f"kick-clean  {cfg.kick}  walker {a.walker}  {a.reps}/row seed {a.seed}  (aim input = row aim)")
    print(f"{'ball err (fwd, left) cm':>24} {'aim':>5} {'dir deg':>13} {'launched':>9} {'peak m/s':>9} "
          f"{'travel m':>9} {'falls':>6} {'crouch':>7}")
    xs, ys = [], []
    for i, (ex, ey, am) in enumerate(rows):
        sl = slice(i * a.reps, (i + 1) * a.reps)
        dv = ldir[sl][~torch.isnan(ldir[sl])]
        dirs = f"{dv.mean():+6.1f}±{dv.std():4.1f}" if len(dv) > 1 else "-"
        print(f"{ex * 100:+11.1f} {ey * 100:+5.1f}          {am:+5.0f} {dirs:>13} {len(dv):>6}/{a.reps} "
              f"{peak[sl].mean():9.2f} {travel[sl].mean():9.2f} {fell[sl].float().mean():6.0%} "
              f"{crouch[sl].float().mean():7.0%}")
        if ex == 0 and ey == 0:
            xs += [am] * len(dv)
            ys += dv.tolist()
    X, Y = torch.tensor(xs), torch.tensor(ys)
    A = torch.stack([torch.ones_like(X), X], 1)
    off, gain = torch.linalg.lstsq(A, Y[:, None]).solution[:, 0].tolist()
    print(f"fit on the centred rows (aim 0, +-15): ball dir = {off:+.1f} deg + {gain:.2f} * aim")


def kick_lineup(a, cfg):
    W = a.reps
    ph, lay = make(W, a.seed, a.walker, cfg)
    dev = ph.device
    g = torch.Generator(device=dev).manual_seed(a.seed)
    rnd = lambda *s: torch.rand(*s, generator=g, device=dev)
    if a.start == "behind":     # the hierarchical attacker's case: already behind the ball, roughly facing the target
        r = 0.2 + 0.15 * rnd(W)
        bear = math.pi + (rnd(W) * 2 - 1) * math.radians(30)
        yaw0 = (rnd(W) * 2 - 1) * math.radians(30)
    else:
        r = 0.3 + 0.3 * rnd(W)
        bear = (rnd(W) * 2 - 1) * math.pi
        yaw0 = (rnd(W) * 2 - 1) * math.pi
    players = torch.stack([r * torch.cos(bear), r * torch.sin(bear), yaw0], 1)[:, None]
    ids = torch.arange(W, device=dev)
    ph.reset(ids, players=players, ball=torch.zeros(W, 2, device=dev))
    target = torch.tensor([3.0, 0.0], device=dev).expand(W, 1, 2).clone()
    done = torch.zeros(W, dtype=torch.bool, device=dev)
    fell = torch.zeros(W, dtype=torch.bool, device=dev)
    t_kick = torch.full((W,), float("nan"), device=dev)
    t_gate = torch.full((W,), float("nan"), device=dev)    # first time inside the kick gate (5 cm, 20 deg)
    t_arr = torch.full((W,), float("nan"), device=dev)     # first time inside the arrival tolerance
    sx, sy = cfg.kick_spot
    for k in range(75):                                   # 15 s of HL steps
        started = lay.stats_t["kicks"][:, 0] > 0
        ended = started & (lay.phase[:, 0] == O.PH_WALK)
        done |= ended | (lay.stats_t["lineup_timeouts"][:, 0] > 0) | (lay.stats_t["ball_gone"][:, 0] > 0)
        opt = torch.where(done, O.OPT_WALK, O.OPT_KICK)[:, None]
        lay.request(opt, target)
        ph.hl_step(torch.zeros(W, 1, 3, device=dev))
        t_kick = torch.where(torch.isnan(t_kick) & started, (k + 1) * 0.2, t_kick)
        fell |= ph.state()["fallen"][:, 0]
        p, yaw = robot_pose(ph)
        bl = ph.ball_xy() - p
        ex = torch.cos(yaw) * bl[:, 0] + torch.sin(yaw) * bl[:, 1] - sx
        ey = -torch.sin(yaw) * bl[:, 0] + torch.cos(yaw) * bl[:, 1] - sy
        tg = target[:, 0] - ph.ball_xy()
        ye = O._wrap(torch.atan2(tg[:, 1], tg[:, 0]) - yaw).abs()
        e = torch.hypot(ex, ey)
        gate = (e < cfg.gate_pos_m) & (ye < math.radians(cfg.gate_yaw_deg)) & ~done
        arr = (e < cfg.lineup_pos_m) & (ye < math.radians(cfg.lineup_yaw_deg)) & ~done
        t_gate = torch.where(torch.isnan(t_gate) & gate, (k + 1) * 0.2, t_gate)
        t_arr = torch.where(torch.isnan(t_arr) & arr, (k + 1) * 0.2, t_arr)
    S = {k: v[:, 0] for k, v in lay.stats_t.items()}
    n = S["kicks_launched"].sum()
    m = S["kick_dir_err_sum"].sum() / n.clamp(min=1)
    sd = (S["kick_dir_err_sq"].sum() / n.clamp(min=1) - m ** 2).clamp(min=0).sqrt()
    tk = t_kick[~torch.isnan(t_kick)]
    q = lambda x: (f"{x[~torch.isnan(x)].median():.1f} s (p90 {x[~torch.isnan(x)].quantile(0.9):.1f}), "
                   f"{int((~torch.isnan(x)).sum())}/{W}") if (~torch.isnan(x)).any() else "never"
    print(f"kick-lineup  {cfg.kick}  walker {a.walker}  {W} robots, seed {a.seed}, start {a.start}, target 3 m; "
          f"arrival {cfg.lineup_pos_m * 100:.0f} cm / {cfg.lineup_yaw_deg:.0f} deg, timeout {cfg.lineup_timeout_s:.0f} s")
    print(f"  first inside the gate ({cfg.gate_pos_m * 100:.0f} cm, {cfg.gate_yaw_deg:.0f} deg): {q(t_gate)}; "
          f"first inside the arrival tolerance: {q(t_arr)}")
    print(f"  kicked {int((S['kicks'] > 0).sum())}/{W}; line-up time to kick start median "
          f"{tk.median() if len(tk) else float('nan'):.1f} s (p90 {tk.quantile(0.9) if len(tk) else float('nan'):.1f}); "
          f"timeouts {int(S['lineup_timeouts'].sum())}, ball gone {int(S['ball_gone'].sum())}, "
          f"gate refusals {int(S['gate_refused'].sum())}, fell in line-up/kick {int(S['fell_in_kick'].sum())}, "
          f"fell at all {int(fell.sum())}")
    print(f"  launched {int(n)}; direction error vs target {float(m):+.1f} ± {float(sd):.1f} deg; "
          f"within ±5.7 deg (= a 0.6 m goal at 3 m) {int(S['kicks_on_target'].sum())}/{int(n)}; "
          f"peak ball speed {float(S['kick_speed_sum'].sum() / n.clamp(min=1)):.2f} m/s")


def kick2_clean(a, cfg):
    """kick_reach_exam's stand rows in the game engine: robot standing 0.5 s on the walker, ball placed (+ velocity),
    then the option layer's reach KICK forced on with the row's aim input and v* (no approach). Per row: touch, time
    to touch, launch direction vs the aim (ball velocity 0.2 s after the touch, as the exam's launch columns), launch
    speed along the aim, ball travel after 5 s (game ball: rolling friction, open floor), falls, hand-back time."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("kre", os.path.join(os.path.dirname(__file__), "..", "kick_reach_exam.py"))
    src = open(spec.origin).read()
    ns = {}
    exec(src[src.index("STAND_ROWS = ["):src.index("GAME_ROWS")], {}, ns)      # the exam's rows, verbatim
    rows = ns["STAND_ROWS"]
    W = len(rows) * a.reps
    ph, lay = make(W, a.seed, a.walker, cfg)
    dev = ph.device
    R = lambda i: torch.tensor([r[i] for r in rows], device=dev, dtype=torch.float).repeat_interleave(a.reps, 0)
    bpos, bvel, aim, vstar = R(1), R(2), torch.deg2rad(R(3)), R(4)
    ids = torch.arange(W, device=dev)
    ph.reset(ids, players=torch.zeros(W, 1, 3, device=dev), ball=torch.full((W, 2), 5.0, device=dev))
    for _ in range(25):
        ph.ll_step()
    p, yaw = robot_pose(ph)
    c, s = torch.cos(yaw), torch.sin(yaw)
    b0 = p + torch.stack([c * bpos[:, 0] - s * bpos[:, 1], s * bpos[:, 0] + c * bpos[:, 1]], 1)
    place_ball(ph, b0)
    ph.qvel[:, ph.ball_v:ph.ball_v + 2] = torch.stack([c * bvel[:, 0] - s * bvel[:, 1], s * bvel[:, 0] + c * bvel[:, 1]], 1)
    lay.phase[:] = O.PH_KICK
    lay.t_phase[:] = 0.0
    lay.aim_in[:, 0] = aim
    lay.k2_vstar[:, 0] = vstar
    lay.k2_touched[:] = False
    lay.k2_launch_done[:] = False
    lay.k2_bias[:, 0] = torch.randn(W, 4, device=dev) * torch.tensor(cfg.kick2_est_bias, device=dev)
    lay.k2_prev_bv[:] = ph.qvel[:, ph.ball_v:ph.ball_v + 2]
    lay.kick_from[:, 0] = b0
    lay.kick_aim[:, 0] = yaw + aim
    lay.launched[:] = False
    ka = torch.stack([torch.cos(yaw + aim), torch.sin(yaw + aim)], 1)
    fell = torch.zeros(W, dtype=torch.bool, device=dev)
    t_touch = torch.full((W,), float("nan"), device=dev)
    l_dir = torch.full((W,), float("nan"), device=dev)
    l_v = torch.full((W,), float("nan"), device=dev)
    t_back = torch.full((W,), float("nan"), device=dev)
    for k in range(250):
        ph.ll_step()
        t = (k + 1) * 0.02
        fell |= tilt_deg(ph) > 60
        tc = lay.k2_touched[:, 0]
        t_touch = torch.where(torch.isnan(t_touch) & tc, lay.k2_t_touch[:, 0], t_touch)
        bv = ph.qvel[:, ph.ball_v:ph.ball_v + 2]
        nl = tc & torch.isnan(l_dir) & (t >= t_touch + 0.2 - 1e-6)
        ang = torch.rad2deg(torch.atan2(ka[:, 0] * bv[:, 1] - ka[:, 1] * bv[:, 0], (ka * bv).sum(1)))
        l_dir = torch.where(nl, ang, l_dir)
        l_v = torch.where(nl, (ka * bv).sum(1), l_v)
        back = torch.isnan(t_back) & (lay.phase[:, 0] != O.PH_KICK)
        t_back = torch.where(back, torch.tensor(t, device=dev), t_back)
        lay.phase[:] = torch.where(lay.phase == O.PH_RECOVER, O.PH_WALK, lay.phase)
    travel = torch.linalg.norm(ph.ball_xy() - b0, dim=-1)
    print(f"kick2-clean  {cfg.kick2}  walker {a.walker}  {a.reps}/row seed {a.seed}  (exam rows, forced KICK, no approach)")
    print(f"{'row':30s} {'touch':>6} {'t_touch':>7} {'launch dir vs aim':>18} {'launch v':>8} {'v*':>4} "
          f"{'travel m':>8} {'back s':>6} {'falls':>5}")
    out = []
    for i, r in enumerate(rows):
        sl = slice(i * a.reps, (i + 1) * a.reps)
        ok = ~torch.isnan(l_dir[sl])
        d = l_dir[sl][ok]
        row = dict(row=r[0], touched=float((~torch.isnan(t_touch[sl])).float().mean()),
                   t_touch=float(t_touch[sl][~torch.isnan(t_touch[sl])].mean()) if (~torch.isnan(t_touch[sl])).any() else float("nan"),
                   launch_dir=float(d.mean()) if len(d) else float("nan"), launch_sd=float(d.std()) if len(d) > 1 else float("nan"),
                   launch_speed=float(l_v[sl][ok].mean()) if ok.any() else float("nan"), vstar=r[4],
                   travel=float(travel[sl][ok].mean()) if ok.any() else float("nan"),
                   back_s=float(t_back[sl][~torch.isnan(t_back[sl])].mean()) if (~torch.isnan(t_back[sl])).any() else float("nan"),
                   falls=float(fell[sl].float().mean()))
        out.append(row)
        print(f"{r[0]:30s} {row['touched']:6.0%} {row['t_touch']:6.2f}s {row['launch_dir']:+8.1f} ± {row['launch_sd']:4.1f} "
              f"{row['launch_speed']:8.2f} {r[4]:4.1f} {row['travel']:8.2f} {row['back_s']:6.2f} {row['falls']:5.0%}")
    if a.json:
        import json
        json.dump(dict(rows=out, kick2=cfg.kick2, seed=a.seed, reps=a.reps), open(a.json, "w"), indent=1)


def dribble(a, cfg):
    rows = DRIB_ROWS
    W = len(rows) * a.reps
    cfg = dataclasses.replace(cfg, dribble_lost_m=1.0, dribble_speed=0.2)   # the exam's ball_lost / speed
    ph, lay = make(W, a.seed, a.walker, cfg)
    dev = ph.device
    ids = torch.arange(W, device=dev)
    players = torch.zeros(W, 1, 3, device=dev)
    ph.reset(ids, players=players, ball=torch.tensor([[0.14, 0.0]], device=dev).repeat(W, 1))
    off = torch.tensor([math.radians(o) for o in rows], device=dev).repeat_interleave(a.reps)
    head = off.clone()                                    # robot starts at yaw 0
    d = torch.stack([torch.cos(head), torch.sin(head)], 1)
    target = (torch.tensor([0.14, 0.0], device=dev) + 50.0 * d)[:, None]
    alive = torch.ones(W, dtype=torch.bool, device=dev)
    fell = torch.zeros(W, dtype=torch.bool, device=dev)
    lost = torch.zeros(W, dtype=torch.bool, device=dev)
    face_t = torch.full((W,), float("nan"), device=dev)
    vs, nv = torch.zeros(W, device=dev), torch.zeros(W, device=dev)
    steps = 75
    for k in range(steps):
        lay.request(torch.full((W, 1), O.OPT_DRIBBLE, device=dev), target)
        for _ in range(F.LL_PER_HL):
            ph.ll_step()
            p, yaw = robot_pose(ph)
            bxy = ph.ball_xy()
            fell |= alive & (tilt_deg(ph) > 60)
            lost |= alive & (torch.linalg.norm(bxy - p, dim=-1) > 1.0)
            alive &= ~(fell | lost)
            facing = O._wrap(head - yaw).abs() < math.radians(20)
            face_t = torch.where(torch.isnan(face_t) & facing & alive, (k + 1) * 0.2, face_t)
            if k >= steps - 40:
                bv = ph.qvel[:, ph.ball_v:ph.ball_v + 2]
                vs += alive.float() * (bv * d).sum(1)
                nv += alive.float()
    v = vs / nv.clamp(min=1)
    print(f"dribble  {cfg.dribble}  walker {a.walker}  {a.reps}/row seed {a.seed}, asked 0.2 m/s, 15 s")
    print(f"{'target':>7} {'ball speed along':>17} {'faces in':>9} {'kept':>5} {'falls':>6}")
    for i, o in enumerate(rows):
        sl = slice(i * a.reps, (i + 1) * a.reps)
        ok = nv[sl] > 0
        vv = v[sl][ok]
        ft = face_t[sl][~torch.isnan(face_t[sl])]
        face = f"{ft.median():5.1f} s" + ("" if len(ft) == a.reps else f" ({len(ft)}/{a.reps})") if len(ft) else "-"
        sp = f"{vv.mean():+.2f} ±{2 * vv.std() / max(len(vv), 1) ** 0.5:.2f}" if len(vv) > 1 else "-"
        print(f"{o:+6d}° {sp:>17} {face:>9} {1 - (lost[sl] | fell[sl]).float().mean():5.0%} {fell[sl].float().mean():6.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["kick-clean", "kick-lineup", "dribble", "kick2-clean"])
    ap.add_argument("--kick2", default=O.SkillCfg.kick2, help="reach kick ckpt (kick2-clean)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--walker", default="avgvx")
    ap.add_argument("--kick", default=O.SkillCfg.kick)
    ap.add_argument("--offset", type=float, default=O.SkillCfg.kick_dir_offset_deg, help="kick_dir_offset_deg")
    ap.add_argument("--gain", type=float, default=O.SkillCfg.kick_dir_gain, help="kick_dir_gain")
    ap.add_argument("--kick-s", type=float, default=O.SkillCfg.kick_s)
    ap.add_argument("--lineup-pos", type=float, default=O.SkillCfg.lineup_pos_m)
    ap.add_argument("--lineup-yaw", type=float, default=O.SkillCfg.lineup_yaw_deg)
    ap.add_argument("--lineup-timeout", type=float, default=O.SkillCfg.lineup_timeout_s)
    ap.add_argument("--start", choices=["any", "behind"], default="any",
                    help="kick-lineup start: 0.3-0.6 m at any bearing/yaw, or 0.2-0.35 m behind the ball (+-30 deg)")
    ap.add_argument("--skill", default=None, help="SkillCfg overrides 'key=val,...' applied last")
    a = ap.parse_args()
    cfg = dataclasses.replace(O.SkillCfg(), kick=a.kick, kick_dir_offset_deg=a.offset, kick_dir_gain=a.gain,
                              kick_s=a.kick_s, lineup_pos_m=a.lineup_pos, lineup_yaw_deg=a.lineup_yaw,
                              lineup_timeout_s=a.lineup_timeout)
    if a.mode == "kick2-clean":
        cfg = dataclasses.replace(cfg, kick_mode="reach", kick2=a.kick2)
    cfg = O.skill_cfg_with(cfg, a.skill)
    with torch.no_grad():
        {"kick-clean": kick_clean, "kick-lineup": kick_lineup, "dribble": dribble, "kick2-clean": kick2_clean}[a.mode](a, cfg)
