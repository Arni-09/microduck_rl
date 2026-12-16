"""Exam for the forgiving kick (BallKickReach, card t_91337096): kick from where the ball is.

  EXAM_DEVICE=cuda uv run python scripts/football/kick_reach_exam.py <ckpt.pt> [<ckpt.pt> ...] [--held] [--json f]
  EXAM_DEVICE=cuda uv run python scripts/football/kick_reach_exam.py <ckpt.pt> ... --offsets [--json f]

Every robot runs one 4.8 s episode of Mjlab-BallKickReach-Flat-MicroDuck (play cfg, pushes off) with a FIXED start per
row: stand rows start from the standing spawn with the ball at a given offset (robot yaw frame, ball centre from the
trunk root) and velocity; game rows start from recorded game states (the task's game bank: robot mid-dribble /
mid-walk + its ball as recorded, rolling included). Aim (+ = left) and target ball speed per row.
  --held   kick B's view: the ball estimate taken at reset and held (kick B / dirgate were trained on it), body slot 0
           (no ball velocity, no target speed). Use it for every checkpoint trained before BallKickReach.
Per row: touched (ball velocity jump > 0.15 m/s within one step = the task's latch), time to touch, direction error
of the ball (touch -> touch + 1 s, vs the aim), kick speed (max ball speed within 0.5 s of the touch), handback-ready
time (first time >= 0.3 s after the touch with tilt < 10 deg), falls, crouched at the end.
EXAM_SEED (default 0) seeds the env and the game-row draw; EXAM_REPS robots per stand row (default 16), 4x per game row.
  --offsets  (BallKickReposition, card t_d6fe4a7c) runs on Mjlab-BallKickReposition-Flat-MicroDuck (its kick latch:
           a strike leaving the ball at >= 0.45 m/s; the actor obs are the reach/launch ones, so launch@200 runs as is)
           and adds 4 game-start rows whose aim is offset from the ball's natural (reflex) direction by 0-10 / 10-20 /
           20-30 / 30-40 deg (random sign; aim = clip(kick_natural_dir(ball y) + offset, +-60), v* ~ U(0.6, 1.4)).
           Per bucket: touch, within 10 deg (launch dir vs aim), median |err|, time to launch median / p90, launch
           speed slope vs v*, falls; then the card's success check. Per-robot rows go into the json.
  --seq ARM  (option A, card t_e3797640; with --offsets) run the option layer's kick sequence instead of the bare kick:
           the walker (EXAM_WALKER, default avgvx = the game's) until the kick starts, then the kick with the PLANNED aim
           input (options.kick2_plan), episodes 10 s. ARM = "approach" (the game's reach LINEUP: kick when the ball is in
           the zone and the predicted residual <= kick2_ok_deg, else lineup_twist) or "turn:<tol deg>:<timeout s>"
           (turn-then-kick, options.turn_twist; ball leaves the zone mid-turn -> approach). Time to launch counts from
           the reset (walk + kick). Extra columns: kick started, ball left reach, turn timeouts, walker time.
"""
import json
import math
import os
import sys

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

TASK = "Mjlab-BallKickReach-Flat-MicroDuck"
TASK_OFFSETS = "Mjlab-BallKickReposition-Flat-MicroDuck"
OFFSET_BUCKETS = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0)]
SPOT = (0.105, -0.042)
STEPS = 240
#        name                       ball (x, y) m       vel (vx, vy) m/s   aim deg  v* m/s
STAND_ROWS = [
    ("spot (kick B's)",            (0.105, -0.042),    (0.0, 0.0),        0.0,     1.0),
    ("spot +4 cm left",            (0.105, -0.002),    (0.0, 0.0),        0.0,     1.0),
    ("+8 cm left (y +0.04)",       (0.105, 0.038),     (0.0, 0.0),        0.0,     1.0),
    ("6 cm right (y -0.10)",       (0.105, -0.102),    (0.0, 0.0),        0.0,     1.0),
    ("7 cm further (x 0.175)",     (0.175, -0.042),    (0.0, 0.0),        0.0,     1.0),
    ("14 cm further (x 0.245)",    (0.245, -0.042),    (0.0, 0.0),        0.0,     1.0),
    ("far left (0.20, +0.04)",     (0.20, 0.04),       (0.0, 0.0),        0.0,     1.0),
    ("close (x 0.075)",            (0.075, -0.042),    (0.0, 0.0),        0.0,     1.0),
    ("spot, aim +25",              (0.105, -0.042),    (0.0, 0.0),        25.0,    1.0),
    ("spot, aim -25",              (0.105, -0.042),    (0.0, 0.0),        -25.0,   1.0),
    ("rolling away 0.2",           (0.105, -0.042),    (0.2, 0.0),        0.0,     1.0),
    ("rolling in 0.2 from x 0.22", (0.22, -0.042),     (-0.2, 0.0),       0.0,     1.0),
    ("rolling across, to the left", (0.13, -0.10),     (0.0, 0.2),        0.0,     1.0),
    ("rolling across, to the right", (0.13, 0.02),     (0.0, -0.2),       0.0,     1.0),
    ("spot, v* 0.6",               (0.105, -0.042),    (0.0, 0.0),        0.0,     0.6),
    ("spot, v* 1.4",               (0.105, -0.042),    (0.0, 0.0),        0.0,     1.4),
]
GAME_ROWS = [("game starts, aim 0", 0.0), ("game starts, aim to goal (clip ±30)", None)]
READY_TILT = math.radians(10)


def build(held, reps, seed, offsets=False, seq=None):
    import torch
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.tasks import mdp
    from episodic_exam import make_env
    cfg = load_env_cfg(TASK_OFFSETS if offsets else TASK, play=True)
    kp = cfg.events["kick_reach"].params
    bank = torch.load(os.path.join(os.path.dirname(__file__), "..", "..", kp["game_bank"]), map_location="cpu")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows, src, row, ball, vel, aim, vstar = [], [], [], [], [], [], []
    for name, b, v, a, vs in STAND_ROWS:
        rows.append((name, reps))
        src += [0] * reps
        row += [0] * reps
        ball += [b] * reps
        vel += [v] * reps
        aim += [math.radians(a)] * reps
        vstar += [vs] * reps
    gn = 4 * reps
    for name, a in GAME_ROWS:
        pick = torch.randint(len(bank["states"]), (gn,), generator=gen, device="cpu")
        rows.append((name, gn))
        src += [1] * gn
        row += pick.tolist()
        ball += bank["ball_rel"][pick].tolist()
        vel += bank["ball_vel"][pick].tolist()
        ag = bank["aim_goal"][pick].clamp(-math.radians(30), math.radians(30))
        aim += ([0.0] * gn if a is not None else ag.tolist())
        vstar += [1.0] * gn
    off_meta = []
    if offsets:
        lim = math.radians(kp["aim_max_deg"])
        for lo, hi in OFFSET_BUCKETS:
            pick = torch.randint(len(bank["states"]), (gn,), generator=gen, device="cpu")
            br = bank["ball_rel"][pick]
            sign = torch.randint(2, (gn,), generator=gen, device="cpu").float() * 2 - 1
            d = sign * torch.deg2rad(lo + (hi - lo) * torch.rand(gn, generator=gen, device="cpu"))
            nat = mdp.kick_natural_dir(br[:, 1] - SPOT[1], *kp["natural_dir"])
            a = (nat + d).clamp(-lim, lim)
            vs = 0.6 + 0.8 * torch.rand(gn, generator=gen, device="cpu")
            rows.append((f"game, aim off reflex {lo:.0f}-{hi:.0f} deg", gn))
            src += [1] * gn
            row += pick.tolist()
            ball += br.tolist()
            vel += bank["ball_vel"][pick].tolist()
            aim += a.tolist()
            vstar += vs.tolist()
            off_meta.append(dict(bucket=(lo, hi), offset=(a - nat).tolist(), nat=nat.tolist(), ball_y=br[:, 1].tolist()))
    kp["fixed"] = dict(robot=torch.tensor(src), row=torch.tensor(row), ball=torch.tensor(ball), vel=torch.tensor(vel),
                       aim=torch.tensor(aim), vstar=torch.tensor(vstar))
    if seq:
        cfg.episode_length_s = 10.0
    if held:
        cfg.observations["actor"].terms["head_command"].params["held"] = True
        cfg.observations["actor"].terms["body_command"].func = mdp.zero_command_padding
        cfg.observations["actor"].terms["body_command"].params = {"dim": 6}
    env = make_env(cfg, len(src))
    return env, rows, torch.tensor(vstar), off_meta


class _Seq:
    """The option layer's reach-kick sequence (football/options.py) on the exam env: walker -> kick at the gate."""

    def __init__(self, arm, u, kick_policy):
        import torch
        from mjlab_microduck import layout as L
        from mjlab_microduck.football import options as O
        from mjlab_microduck.football import walkers
        self.O, self.u, self.kick_policy = O, u, kick_policy
        c = O.SkillCfg()
        if arm.startswith("turn"):
            _, tol, tout = arm.split(":")
            import dataclasses
            c = dataclasses.replace(c, kick2_turn=True, kick2_turn_tol_deg=float(tol), kick2_turn_timeout_s=float(tout))
        self.c, self.arm = c, arm
        self.walker = walkers.load_policy(walkers.resolve_walker(os.environ.get("EXAM_WALKER", "avgvx")).walk).to(u.device)
        self.obs_idx = torch.as_tensor(L.legacy_obs_index(), device=u.device)
        self.act_idx = torch.as_tensor(L.legacy_action_index(), device=u.device)
        self.mouth = L.MOUTH
        self.mouth_a = L.MOUTH_CLOSED - L.MOUTH_HOME
        N, d = u.num_envs, u.device
        self.kicking = torch.zeros(N, dtype=torch.bool, device=d)
        self.t_turn = torch.zeros(N, device=d)
        self.fellback = torch.zeros(N, dtype=torch.bool, device=d)
        self.left = torch.zeros(N, dtype=torch.bool, device=d)
        self.timeout = torch.zeros(N, dtype=torch.bool, device=d)
        self.t_start = torch.full((N,), float("nan"), device=d)
        self.resid0 = torch.zeros(N, device=d)
        self.resid_go = torch.full((N,), float("nan"), device=d)

    def act(self, obs, t, kd):
        import torch
        O, c, u = self.O, self.c, self.u
        robot, ball = u.scene["robot"], u.scene["ball"]
        q = robot.data.root_link_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        pos = robot.data.root_link_pos_w[:, :2]
        b = ball.data.root_link_pos_w[:, :2]
        bv = ball.data.root_link_lin_vel_w[:, :2]
        rel = b - pos
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        bx, by = cy * rel[:, 0] + sy * rel[:, 1], -sy * rel[:, 0] + cy * rel[:, 1]
        aim = torch.atan2(kd[:, 1], kd[:, 0])
        yaw_err = O._wrap(aim - yaw)
        a_deg, resid = O.kick2_plan(c, bx, by, yaw_err)
        if t == 0:
            self.resid0 = resid.clone()
        zx0, zx1, zy0, zy1 = c.kick2_zone
        inz = (bx >= zx0) & (bx <= zx1) & (by >= zy0) & (by <= zy1)
        slow = bv.norm(dim=1) <= c.kick2_ball_max
        wk = ~self.kicking if t < c.lineup_timeout_s else torch.zeros_like(self.kicking)
        if c.kick2_turn:
            turn = wk & inz & ~self.fellback
            left = wk & ~inz & ~self.fellback & (self.t_turn > 0)
            self.fellback |= left
            self.left |= left
            t_out = turn & (self.t_turn >= c.kick2_turn_timeout_s)
            go_t = turn & slow & ((resid.abs() <= c.kick2_turn_tol_deg) | t_out)
            self.timeout |= go_t & (resid.abs() > c.kick2_turn_tol_deg)
            go = go_t | (wk & self.fellback & inz & slow & (resid.abs() <= c.kick2_ok_deg))
            turning = turn & ~go
            self.t_turn = torch.where(turn, self.t_turn + u.step_dt, self.t_turn)
        else:
            go = wk & inz & slow & (resid.abs() <= c.kick2_ok_deg)
            turning = torch.zeros_like(go)
        if go.any():      # kick starts: the planned aim input, fresh touch latch (a walker nudge is not the kick)
            from mjlab_microduck.tasks import mdp
            kr = mdp._kick_reach_buffers(u)
            u._kick_aim = torch.where(go, torch.deg2rad(a_deg), u._kick_aim)
            for f in ("touched", "launched"):
                setattr(kr, f, getattr(kr, f) & ~go)
            kr.v_launch = torch.where(go[:, None], 0.0, kr.v_launch)
            self.t_start = torch.where(go, torch.tensor(t, device=u.device), self.t_start)
            self.resid_go = torch.where(go, resid, self.resid_go)
        self.kicking |= go
        # walker twist: approach (lineup_twist) or pivot; nothing after the line-up timeout (stand)
        tw = O.lineup_twist(pos, yaw, b, aim - math.radians(c.kick2_off_deg), c.kick2_approach_spot)
        if c.kick2_turn:
            tw = torch.where(turning[:, None], O.turn_twist(c, bx, by, resid), tw)
        if t >= c.lineup_timeout_s:
            tw = torch.zeros_like(tw)
        lo = obs["actor"][:, self.obs_idx].clone()
        lo[:, 48:51] = tw
        lo[:, 51:61] = 0.0
        aw = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
        aw[:, self.act_idx] = self.walker(lo)
        aw[:, self.mouth] = self.mouth_a
        ak = self.kick_policy(obs)
        return torch.where(self.kicking[:, None], ak, aw)


def run(ckpt, held, reps, seed, offsets=False, seq=None):
    import torch
    from episodic_exam import load_policy
    env, rows, vstar, off_meta = build(held, reps, seed, offsets, seq)
    policy = load_policy(env, TASK_OFFSETS if offsets else TASK, ckpt)
    u = env.unwrapped
    ball, robot, tm = u.scene["ball"], u.scene["robot"], u.termination_manager
    u.reset(seed=seed)
    obs = env.get_observations()
    N = u.num_envs
    from mjlab_microduck.tasks import mdp
    kd = mdp._ball_kick_dir(u).clone()
    alive = torch.ones(N, dtype=torch.bool, device=u.device)
    fell = torch.zeros(N, dtype=torch.bool, device=u.device)
    t_touch = torch.full((N,), float("nan"), device=u.device)
    p_touch = torch.zeros(N, 2, device=u.device)
    p_1s = torch.zeros(N, 2, device=u.device)
    have_1s = torch.zeros(N, dtype=torch.bool, device=u.device)
    vmax = torch.zeros(N, device=u.device)
    v_launch = torch.zeros(N, 2, device=u.device)        # ball velocity 0.2 s after the touch (BallKickLaunch's score)
    have_launch = torch.zeros(N, dtype=torch.bool, device=u.device)
    ready = torch.full((N,), float("nan"), device=u.device)
    sq = _Seq(seq, u, policy) if seq else None
    with torch.inference_mode():
        for k in range(STEPS if not seq else 450):
            obs, _, _, _ = env.step(policy(obs) if sq is None else sq.act(obs, k * u.step_dt, kd))
            t = (k + 1) * u.step_dt
            f = tm.get_term("fell_over")
            fell |= f & alive
            alive &= ~f
            kr = mdp._kick_reach_update(u)
            bp = ball.data.root_link_pos_w[:, :2]
            new = alive & kr.touched & torch.isnan(t_touch)
            if sq is not None:          # only the kick's own strike (the latch is cleared at the kick start)
                new &= sq.kicking
            t_touch = torch.where(new, kr.t_touch, t_touch)
            p_touch = torch.where(new[:, None], bp, p_touch)
            since = t - t_touch
            spd = ball.data.root_link_lin_vel_w[:, :2].norm(dim=1)
            vmax = torch.where(alive & (since <= 0.5), torch.maximum(vmax, spd), vmax)
            upd = alive & (since <= 1.0)
            p_1s = torch.where(upd[:, None], bp, p_1s)
            have_1s |= upd
            nl = alive & kr.launched & ~have_launch
            v_launch = torch.where(nl[:, None], kr.v_launch, v_launch)
            have_launch |= nl
            tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))
            rd = alive & torch.isnan(ready) & (since >= 0.3) & (tilt < READY_TILT)
            ready = torch.where(rd, torch.tensor(t, device=u.device), ready)
    crouched = alive & ((robot.data.root_link_pos_w[:, 2] < 0.10) |
                        (robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(15))))
    d = p_1s - p_touch
    ang = torch.rad2deg(torch.atan2(kd[:, 0] * d[:, 1] - kd[:, 1] * d[:, 0], (kd * d).sum(1)))
    touched = ~torch.isnan(t_touch) & have_1s & (d.norm(dim=1) > 0.05)
    l_ang = torch.rad2deg(torch.atan2(kd[:, 0] * v_launch[:, 1] - kd[:, 1] * v_launch[:, 0], (kd * v_launch).sum(1)))
    l_fwd = (kd * v_launch).sum(1)
    out, i0 = [], 0
    hdr = (f"{'row':32s} {'n':>4} {'touch':>6} {'t_touch':>8} {'dir err (+=left)':>17} {'|err|<=10':>9} "
           f"{'kick m/s':>9} {'v*':>4} {'ready s':>8} {'falls':>6} {'crouch':>6} {'launch dir':>10} {'launch v':>8}")
    print(f"\nkick-reach exam  {ckpt}  {'HELD obs (kick B view)' if held else 'live obs'}  seed {seed}  "
          f"({STEPS / 50:.1f} s, pushes off)\n{hdr}")
    for name, n in rows:
        s = slice(i0, i0 + n)
        i0 += n
        tc = touched[s]
        a = ang[s][tc]
        r = dict(row=name, n=n, touched=float(tc.float().mean()), falls=float(fell[s].float().mean()),
                 crouched=float(crouched[s].float().mean()), vstar=float(vstar[s].mean()))
        r["t_touch"] = float(t_touch[s][tc].mean()) if tc.any() else float("nan")
        r["dir_mean"] = float(a.mean()) if len(a) else float("nan")
        r["dir_sd"] = float(a.std()) if len(a) > 1 else float("nan")
        r["within10"] = float((a.abs() <= 10).float().mean()) if len(a) else float("nan")
        r["kick_speed"] = float(vmax[s][tc].mean()) if tc.any() else float("nan")
        tl = tc & have_launch[s]
        r["launch_dir"] = float(l_ang[s][tl].mean()) if tl.any() else float("nan")
        r["launch_speed"] = float(l_fwd[s][tl].mean()) if tl.any() else float("nan")
        rr = ready[s][tc]
        r["ready_s"] = float(rr[~torch.isnan(rr)].mean()) if (~torch.isnan(rr)).any() else float("nan")
        out.append(r)
        print(f"{name:32s} {n:4d} {r['touched']:6.0%} {r['t_touch']:7.2f}s {r['dir_mean']:+8.1f} ± {r['dir_sd']:4.1f}° "
              f"{r['within10']:9.0%} {r['kick_speed']:9.2f} {r['vstar']:4.1f} {r['ready_s']:7.2f}s {r['falls']:6.0%} "
              f"{r['crouched']:6.0%} {r['launch_dir']:+9.1f}° {r['launch_speed']:8.2f}")
    if off_meta:
        out.append(_offset_report(rows, off_meta, touched & have_launch, l_ang, l_fwd, t_touch, fell, vstar, sq))
    env.close()
    return out


def _slope(x, y):
    import torch
    if len(x) < 3:
        return float("nan")
    xm, ym = x.mean(), y.mean()
    return float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum().clamp(min=1e-9))


def _offset_report(rows, off_meta, ok, l_ang, l_fwd, t_touch, fell, vstar, sq=None):
    """Bucket table for the --offsets rows (the last len(off_meta) rows) + the card's success check."""
    import torch
    from mjlab_microduck.tasks import mdp
    ok, l_ang, l_fwd, t_touch, fell = ok.cpu(), l_ang.cpu(), l_fwd.cpu(), t_touch.cpu(), fell.cpu()
    vstar = vstar.cpu()
    n_off = len(off_meta)
    i0 = sum(n for _, n in rows[:-n_off])
    t_l = t_touch + mdp.KICK_LAUNCH_S
    print(f"\n  aim offset from the reflex (game starts, v* ~ U(0.6, 1.4); launch dir = ball velocity 0.2 s after the strike)\n"
          f"  {'bucket':>9} {'n':>4} {'touch':>6} {'w10':>5} {'med|err|':>8} {'mean err':>8} {'t_launch med/p90':>17} "
          f"{'v slope':>7} {'falls':>6}")
    if sq is not None:
        print(f"  sequence {sq.arm}: kick started / ball left reach mid-turn / turn timeouts / walker s (med) / "
              f"|predicted residual| at start -> at the kick (med)")
    seqcols = {}
    if sq is not None:
        seqcols = dict(started=(~torch.isnan(sq.t_start)).cpu(), left=sq.left.cpu(), timeout=sq.timeout.cpu(),
                       t_start=sq.t_start.cpu(), r0=sq.resid0.abs().cpu(), rgo=sq.resid_go.abs().cpu())
    buckets, per_robot = [], []
    all_s = []
    for (name, n), m in zip(rows[-n_off:], off_meta):
        s = slice(i0, i0 + n)
        i0 += n
        k = ok[s]
        e = l_ang[s][k]
        tl = t_l[s][k]
        b = dict(bucket=m["bucket"], n=n, touched=float(k.float().mean()), falls=float(fell[s].float().mean()),
                 within10=float((e.abs() <= 10).float().mean()) if len(e) else float("nan"),
                 med_abs_err=float(e.abs().median()) if len(e) else float("nan"),
                 mean_err=float(e.mean()) if len(e) else float("nan"),
                 t_launch_med=float(tl.median()) if len(tl) else float("nan"),
                 t_launch_p90=float(tl.quantile(0.9)) if len(tl) else float("nan"),
                 speed_slope=_slope(vstar[s][k], l_fwd[s][k]))
        if seqcols:
            st = seqcols["started"][s]
            b.update(started=float(st.float().mean()), left_reach=float(seqcols["left"][s].float().mean()),
                     turn_timeout=float(seqcols["timeout"][s].float().mean()),
                     walk_s_med=float(seqcols["t_start"][s][st].median()) if st.any() else float("nan"),
                     resid0_med=float(seqcols["r0"][s].median()),
                     resid_go_med=float(seqcols["rgo"][s][st].median()) if st.any() else float("nan"))
        buckets.append(b)
        all_s.append(s)
        print(f"  {b['bucket'][0]:3.0f}-{b['bucket'][1]:2.0f} deg {n:4d} {b['touched']:6.0%} {b['within10']:5.0%} "
              f"{b['med_abs_err']:7.1f}° {b['mean_err']:+7.1f}° {b['t_launch_med']:7.2f} / {b['t_launch_p90']:4.2f} s "
              f"{b['speed_slope']:7.2f} {b['falls']:6.0%}")
        if seqcols:
            print(f"  {'':9} seq: started {b['started']:4.0%}  left reach {b['left_reach']:4.0%}  timeouts "
                  f"{b['turn_timeout']:4.0%}  walker {b['walk_s_med']:4.2f} s  resid {b['resid0_med']:4.1f} -> "
                  f"{b['resid_go_med']:4.1f} deg")
        for j in range(n):
            g = s.start + j
            per_robot.append(dict(bucket=m["bucket"], offset_deg=math.degrees(m["offset"][j]),
                                  nat_deg=math.degrees(m["nat"][j]), ball_y=m["ball_y"][j], ok=bool(ok[g]),
                                  launch_err_deg=float(l_ang[g]), t_launch=float(t_l[g]), vstar=float(vstar[g]),
                                  launch_v=float(l_fwd[g]), fell=bool(fell[g])))
    idx = torch.cat([torch.arange(s.start, s.stop, device="cpu") for s in all_s])
    k = ok[idx]
    e, tl = l_ang[idx][k], t_l[idx][k]
    tot = dict(touched=float(k.float().mean()), within10=float((e.abs() <= 10).float().mean()),
               t_launch_med=float(tl.median()), falls=float(fell[idx].float().mean()),
               speed_slope=_slope(vstar[idx][k], l_fwd[idx][k]))
    if seqcols:
        tot.update(started=float(seqcols["started"][idx].float().mean()),
                   left_reach=float(seqcols["left"][idx].float().mean()),
                   turn_timeout=float(seqcols["timeout"][idx].float().mean()))
    w2030 = next(b["within10"] for b in buckets if b["bucket"] == (20.0, 30.0))
    checks = [("within10 all >= 60%", tot["within10"] >= 0.60), ("within10 20-30 >= 40%", w2030 >= 0.40),
              ("touch >= 90%", tot["touched"] >= 0.90), ("median t_launch <= 1.0 s", tot["t_launch_med"] <= 1.0),
              ("falls <= 2%", tot["falls"] <= 0.02), ("speed slope >= 0.6", tot["speed_slope"] >= 0.6)]
    print(f"  {'all':>9} {len(idx):4d} {tot['touched']:6.0%} {tot['within10']:5.0%} {'':8} {'':8} "
          f"{tot['t_launch_med']:7.2f} s{'':9} {tot['speed_slope']:7.2f} {tot['falls']:6.0%}")
    print("  success: " + ", ".join(f"{c} {'PASS' if v else 'FAIL'}" for c, v in checks))
    return dict(row="offsets", buckets=buckets, total=tot, checks={c: bool(v) for c, v in checks}, per_robot=per_robot)


if __name__ == "__main__":
    os.nice(10)
    use_exam_device()
    import torch
    torch.set_num_threads(4)
    import mjlab_microduck.tasks  # noqa: F401
    args = sys.argv[1:]
    held = "--held" in args
    offsets = "--offsets" in args
    js = None
    if "--json" in args:
        js = args[args.index("--json") + 1]
        args = [a for a in args if a not in ("--json", js)]
    seq = None
    if "--seq" in args:
        seq = args[args.index("--seq") + 1]
        args = [a for a in args if a not in ("--seq", seq)]
        assert offsets, "--seq needs --offsets"
    ckpts = [a for a in args if not a.startswith("--")]
    seed, reps = int(os.environ.get("EXAM_SEED", 0)), int(os.environ.get("EXAM_REPS", 16))
    res = {c: run(c, held, reps, seed, offsets, seq) for c in ckpts}
    if js:
        os.makedirs(os.path.dirname(js) or ".", exist_ok=True)
        json.dump(dict(held=held, offsets=offsets, seq=seq, seed=seed, reps=reps, results=res), open(js, "w"), indent=1)
