"""Skill exam: give every robot a fixed command, run one 19 s episode, measure what it does.

  uv run scripts/football/skill_exam.py <ckpt.pt> [<ckpt.pt> ...] <skill>   # skill: walk | dribble | dribble2  (CPU, headless)

Each row = one command, 8 robots. A row passes when the robots move at the asked speed and
turn rate (after a 2 s start), nobody falls and (dribble) the ball stays with them.
The skill passes when every row passes. Pushes are off: this grades the skill, not robustness.

Pass several checkpoints in one call rather than running calls in parallel. On the Metal venv
(scripts/football/metal/setup.sh) all checkpoints share ONE simulation, each policy driving its own slice of
robots, so the GPU's fixed per-step cost is paid once. On CPU (Warp's backend is single-threaded)
rows are split across processes (≤ EXAM_WORKERS, default 4). Workers run at nice 10.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

# Pass marks
SPEED_TOL = float(os.environ.get("EXAM_SPEED_TOL", 0.05))  # m/s, mean forward speed vs asked (WalkSpeed card: 0.02)
TURN_TOL = 0.15      # rad/s, mean turn rate vs asked
MAX_FALLS = 0.0      # fraction of robots in a row
MIN_BALL_KEPT = 0.9  # fraction of robots that still have the ball at the end

# skill -> (task, [(forward m/s, turn rad/s), ...])
SKILLS = {
    "walk": ("Mjlab-Velocity-Flat-MicroDuck", [
        (0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.4, 0.0), (-0.2, 0.0),
        (0.2, 0.5), (0.2, -0.5), (0.0, 0.8), (0.0, -0.8),
    ]),
    "dribble": ("Mjlab-Dribble-Flat-MicroDuck", [
        (0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0),
        (0.2, 0.3), (0.2, -0.3), (0.2, 0.4), (0.2, -0.4), (0.1, 0.6), (0.1, -0.6),
    ]),
}
SKILLS["dribble2"] = ("Mjlab-Dribble2-Flat-MicroDuck", SKILLS["dribble"][1])  # same exam, v2 rewards
SKILLS["dribble_truth"] = ("Mjlab-DribbleTruth-Flat-MicroDuck", SKILLS["dribble"][1])  # true ball position as input
SKILLS["dribble_head"] = ("Mjlab-DribbleHead-Flat-MicroDuck", SKILLS["dribble"][1])  # GC2093, free head, memory
REPS = int(os.environ.get("EXAM_REPS", 8))  # robots per row (16+ when comparing checkpoints)
SEED = int(os.environ.get("EXAM_SEED", 0))  # rerun with another seed to see the exam's own noise
SETTLE, STEPS = 100, 950  # 2 s start ignored; 19 s (episode = 20 s)
# Heading drift on the straight rows (asked turn 0): world-yaw change / 5 s per robot, over the first 5 s
# (start from standing included, as in a game handover) and over 2-7 s (steady gait).
DRIFT_WINDOWS = ((0, 250), (100, 350))  # policy steps (50 Hz)
# Constraint rows per robot. Training cfgs allocate 1500 for rough terrain; flat exams peak at ~56
# (measured on dribble2) and the solver pays for every allocated row. Exact unless it overflows,
# which run() checks.
NJMAX = 150


def run(ckpts, skill, a, b):
    """Simulate rows[a:b] for every ckpt in one env; per ckpt, [(fwd, turn, falls, kept, dist)] per row."""
    os.nice(10)  # yield to interactive apps; costs nothing when the machine is idle
    if os.environ.get("EXAM_VERBOSE") != "1":  # 8 workers × env/runner banners = ~70 KB of noise
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1), os.dup2(devnull, 2)  # exceptions still reach the parent via the future
    from dataclasses import asdict

    import torch

    use_exam_device()
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    import warp as wp
    from mjlab_microduck.tasks import mdp

    torch.set_num_threads(1)  # one core per worker; the pool provides the parallelism
    task, rows = SKILLS[skill][0], SKILLS[skill][1][a:b]
    per = REPS * len(rows)  # robots per checkpoint; env layout = [ckpt][row][rep]
    N = per * len(ckpts)
    cmd = torch.tensor(rows).repeat_interleave(REPS, 0).repeat(len(ckpts), 1)  # (N, 2)

    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = N
    cfg.sim.njmax = NJMAX
    cfg.events.pop("push_robot", None)
    tw = cfg.commands["twist"]
    tw.resampling_time_range, tw.rel_standing_envs = (1e9, 1e9), 0.0
    cfg.curriculum.pop("standing_envs", None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    policies = []
    for c in ckpts:  # one runner per checkpoint: each policy keeps its own weights + obs normalizer
        runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device=DEV)
        runner.load(c, load_cfg={"actor": True}, strict=True, map_location=DEV)
        policies.append(runner.get_inference_policy(device=DEV))
    slices = [slice(i * per, (i + 1) * per) for i in range(len(ckpts))]
    u = env.unwrapped
    robot, twist, tm = u.scene["robot"], u.command_manager.get_term("twist"), u.termination_manager
    has_ball = "ball" in u.scene.entities

    def set_cmd():
        twist.vel_command_b[:, 0], twist.vel_command_b[:, 1], twist.vel_command_b[:, 2] = cmd[:, 0], 0.0, cmd[:, 1]

    alive = torch.ones(N, dtype=torch.bool)
    fell, lost = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
    vx_sum, wz_sum, n = torch.zeros(N), torch.zeros(N), torch.zeros(N)
    ball_d, vis_sum = torch.zeros(N), torch.zeros(N)
    head_ids = robot.find_joints(("neck_pitch", "head_pitch", "head_yaw"), preserve_order=True)[0]
    head0 = robot.data.default_joint_pos[:, head_ids]
    head_sum, head_sq, head_v2 = torch.zeros(N, 3), torch.zeros(N, 3), torch.zeros(N)
    nefc = wp.to_torch(u.sim.wp_data.nefc)  # live view of constraint rows per robot
    peak = torch.zeros((), dtype=nefc.dtype)
    yaw_at = {}  # step -> unwrapped world yaw (N,)
    yaw_prev, yaw_unw = None, torch.zeros(N)
    u.reset(seed=SEED)
    set_cmd()
    obs = env.get_observations()
    with torch.inference_mode():
        for t in range(STEPS):
            set_cmd()
            obs, _, _, _ = env.step(torch.cat([p(obs[s]) for p, s in zip(policies, slices)]))
            peak = torch.maximum(peak, nefc.max())
            yaw = robot.data.heading_w.detach().to(yaw_unw.device).clone()
            if yaw_prev is not None:
                yaw_unw += torch.remainder(yaw - yaw_prev + torch.pi, 2 * torch.pi) - torch.pi
            yaw_prev = yaw
            if any(t + 1 in w for w in DRIFT_WINDOWS):
                yaw_at[t + 1] = yaw_unw.clone()
            if t == 0:
                yaw_at[0] = yaw_unw.clone()
            fell |= alive & tm.get_term("fell_over")
            if has_ball:
                lost |= alive & tm.get_term("ball_lost")
            alive &= ~(fell | lost)
            if t >= SETTLE:
                m = alive.float()
                vx_sum += m * robot.data.root_link_lin_vel_b[:, 0]
                wz_sum += m * robot.data.root_link_ang_vel_b[:, 2]
                n += m
                if has_ball:
                    ball_d += m * mdp.dribble_ball_pos_yaw(u).norm(dim=1)
                    vis_sum += m * mdp.dribble_ball_in_camera_view(u).float()
                h = robot.data.joint_pos[:, head_ids] - head0
                head_sum += m[:, None] * h
                head_sq += m[:, None] * h.square()
                head_v2 += m * robot.data.joint_vel[:, head_ids].square().sum(1)

    if peak >= NJMAX:
        raise RuntimeError(f"constraint rows hit NJMAX={NJMAX} (physics truncated): raise NJMAX")
    n = n.clamp(min=1)
    vx, wz, bd, vis = vx_sum / n, wz_sum / n, ball_d / n, vis_sum / n
    hm = head_sum / n[:, None]
    hs = (head_sq / n[:, None] - hm.square()).clamp(min=0).sqrt()
    hv = (head_v2 / n).sqrt()
    drifts = [(yaw_at[b] - yaw_at[a]) / ((b - a) * u.step_dt) for a, b in DRIFT_WINDOWS]
    out = []
    for k in range(len(ckpts)):
        res = []
        for i in range(len(rows)):
            s = slice(k * per + i * REPS, k * per + (i + 1) * REPS)
            res.append((vx[s].mean().item(), wz[s].mean().item(), fell[s].float().mean().item(),
                        1 - lost[s].float().mean().item() if has_ball else None, bd[s].mean().item(),
                        vis[s].mean().item(), hm[s].mean(0).tolist(), hs[s].mean(0).tolist(), hv[s].mean().item(),
                        2 * wz[s].std().item() / REPS ** 0.5, 2 * vx[s].std().item() / REPS ** 0.5,
                        [(d[s][~fell[s]].mean().item(), d[s][~fell[s]].abs().mean().item(),
                          d[s][~fell[s]].abs().max().item()) if (~fell[s]).any()
                         else (float("nan"),) * 3 for d in drifts]))
        out.append(res)
    return out


def report(ckpt, skill, res):
    rows, has_ball = SKILLS[skill][1], res[0][3] is not None
    print(f"\n{skill} exam  {ckpt}  ({REPS} robots per row, seed {SEED}, {STEPS / 50:.0f} s, no pushes)")
    print(f"{'asked fwd/turn':>16} {'went fwd/turn':>21} {'falls':>6}"
          + (f" {'ball kept':>9} {'ball dist':>9} {'in view':>7}" if has_ball else "")
          + f"  {'head Δ neck/pitch/yaw (±sd)':>30} {'head rms':>8}"
          + f"  {'drift 0-5s / 2-7s (mean |mean| max) r/s':>44}  result")
    ok_all = True
    for (cx, cz), (mx, mz, f, kept, dist, vis, hm, hs, hv, mz_ci, mx_ci, dr) in zip(rows, res):
        ok = abs(mx - cx) <= SPEED_TOL and abs(mz - cz) <= TURN_TOL and f <= MAX_FALLS and (not has_ball or kept >= MIN_BALL_KEPT)
        ok_all &= ok
        line = f"{cx:+7.2f} / {cz:+5.2f}  {mx:+7.3f}±{mx_ci:.3f} / {mz:+5.2f}±{mz_ci:.2f} (err {mx - cx:+.3f})  {f:6.0%}"
        if has_ball:
            line += f" {kept:9.0%} {dist:8.2f}m {vis:7.0%}"
        line += "  " + " ".join(f"{a:+.2f}±{b:.2f}" for a, b in zip(hm, hs)) + f" {hv:6.2f}r/s"
        line += "  " + (" / ".join(f"{m:+.3f} {a:.3f} {x:.3f}" for m, a, x in dr) if cz == 0 and cx != 0 else " " * 44)
        print(line + ("  pass" if ok else "  FAIL"))
    print("speed/turn ±x = 2 SE across the row's robots: a change between checkpoints smaller than that is noise")
    print("drift = heading change / 5 s on straight rows (world yaw), signed mean, mean |drift|, worst robot; not graded")
    print(f"marks: speed ±{SPEED_TOL} m/s, turn ±{TURN_TOL} rad/s, falls ≤{MAX_FALLS:.0%}"
          + (f", ball kept ≥{MIN_BALL_KEPT:.0%}" if has_ball else ""))
    print(f"SKILL {'PASSED' if ok_all else 'FAILED'}")


if __name__ == "__main__":
    *ckpts, skill = sys.argv[1:]
    nrows = len(SKILLS[skill][1])
    if DEV != "cpu" or find_spec("warp_metal") and os.environ.get("MJLAB_SIM_DEVICE", "") in ("", "metal:0"):
        with ProcessPoolExecutor(1) as pool:  # GPU (EXAM_DEVICE=cuda / Metal): everything in one sim (subprocess = quiet + niced)
            for c, res in zip(ckpts, pool.submit(run, ckpts, skill, 0, nrows).result()):
                report(c, skill, res)
        sys.exit()
    workers = int(os.environ.get("EXAM_WORKERS", min(4, os.cpu_count() or 1)))  # ~1.1 GB RAM each
    k = max(1, min(nrows, workers // len(ckpts)))  # shards per checkpoint
    cuts = [round(i * nrows / k) for i in range(k + 1)]
    with ProcessPoolExecutor(min(workers, k * len(ckpts))) as pool:
        futs = {c: [pool.submit(run, [c], skill, a, b) for a, b in zip(cuts, cuts[1:])] for c in ckpts}
        for c in ckpts:
            report(c, skill, [r for f in futs[c] for r in f.result()[0]])
