"""Exam for the forgiving kick (BallKickReach, card t_91337096): kick from where the ball is.

  EXAM_DEVICE=cuda uv run python scripts/football/kick_reach_exam.py <ckpt.pt> [<ckpt.pt> ...] [--held] [--json f]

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
"""
import json
import math
import os
import sys

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

TASK = "Mjlab-BallKickReach-Flat-MicroDuck"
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


def build(held, reps, seed):
    import torch
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.tasks import mdp
    from episodic_exam import make_env
    cfg = load_env_cfg(TASK, play=True)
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
    kp["fixed"] = dict(robot=torch.tensor(src), row=torch.tensor(row), ball=torch.tensor(ball), vel=torch.tensor(vel),
                       aim=torch.tensor(aim), vstar=torch.tensor(vstar))
    if held:
        cfg.observations["actor"].terms["head_command"].params["held"] = True
        cfg.observations["actor"].terms["body_command"].func = mdp.zero_command_padding
        cfg.observations["actor"].terms["body_command"].params = {"dim": 6}
    env = make_env(cfg, len(src))
    return env, rows, torch.tensor(vstar)


def run(ckpt, held, reps, seed):
    import torch
    from episodic_exam import load_policy
    env, rows, vstar = build(held, reps, seed)
    policy = load_policy(env, TASK, ckpt)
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
    with torch.inference_mode():
        for k in range(STEPS):
            obs, _, _, _ = env.step(policy(obs))
            t = (k + 1) * u.step_dt
            f = tm.get_term("fell_over")
            fell |= f & alive
            alive &= ~f
            kr = mdp._kick_reach_update(u)
            bp = ball.data.root_link_pos_w[:, :2]
            new = alive & kr.touched & torch.isnan(t_touch)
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
    env.close()
    return out


if __name__ == "__main__":
    os.nice(10)
    use_exam_device()
    import torch
    torch.set_num_threads(4)
    import mjlab_microduck.tasks  # noqa: F401
    args = sys.argv[1:]
    held = "--held" in args
    js = None
    if "--json" in args:
        js = args[args.index("--json") + 1]
        args = [a for a in args if a not in ("--json", js)]
    ckpts = [a for a in args if not a.startswith("--")]
    seed, reps = int(os.environ.get("EXAM_SEED", 0)), int(os.environ.get("EXAM_REPS", 16))
    res = {c: run(c, held, reps, seed) for c in ckpts}
    if js:
        os.makedirs(os.path.dirname(js) or ".", exist_ok=True)
        json.dump(dict(held=held, seed=seed, reps=reps, results=res), open(js, "w"), indent=1)
