"""Push exam: falls of a walker vs disturbance size, direction and type (card t_946e6f8b).

  EXAM_DEVICE=cuda uv run scripts/football/push_exam.py <ckpt.pt> [<ckpt.pt> ...]

Every robot walks with a fixed command; once, at t = 3 s + U(0, 0.6) s (a random gait phase), it gets
one disturbance, and the row counts the robots that fall (tilt > 60 deg) within 3 s after it.
Disturbance size is a velocity change dv (m/s) = impulse / robot mass, the unit the football fall
diagnosis measures robot-robot contacts in (scripts/football/game/fall_diag.py) and the training push
DR uses (push_by_setting_velocity, +-0.3 m/s per axis):
  kick    dv added to the root velocity at once (= the training push DR)
  shove   horizontal force on the trunk for 0.1 s, F = m dv / 0.1 (a body bump; game contacts last
          0.06 s median, peak force p50 5 N)
  trip    the same force-time on ONE foot (left or right at random): a foot hooked or stepped on
          by another robot (feet / legs contacts are the ones followed by falls in the game)
Directions in the robot's yaw frame: the push points forward / back / left / right.
Commands: stand (0, 0) and walk (0.3 m/s, 0). 16 robots per row (EXAM_REPS), seed EXAM_SEED.
Robot model / gears = the walker task's (set MICRODUCK_PLASTIC_GEARS=1 for the football game's gears).
"""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

TASK = os.environ.get("PUSH_EXAM_TASK", "Mjlab-Velocity-Flat-MicroDuck")
REPS = int(os.environ.get("EXAM_REPS", 16))
SEED = int(os.environ.get("EXAM_SEED", 0))
CMDS = ((0.0, 0.0), (0.3, 0.0))
MODES = {"kick": (0.2, 0.4, 0.6, 0.8), "shove": (0.2, 0.4, 0.6, 0.8), "trip": (0.1, 0.2, 0.3, 0.4)}
DIRS = (("fwd", 0.0), ("back", math.pi), ("left", math.pi / 2), ("right", -math.pi / 2))
PUSH_T, PUSH_JITTER, AFTER = 3.0, 0.6, 3.0
FORCE_S = 0.1
ROWS = [(c, mode, mag, dn, da) for c in CMDS for mode, mags in MODES.items() for mag in mags for dn, da in DIRS]
NJMAX = 150


def run(ckpts):
    from dataclasses import asdict

    import torch

    use_exam_device()
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    per = REPS * len(ROWS)
    N = per * len(ckpts)
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = N
    cfg.sim.njmax = NJMAX
    cfg.events.pop("push_robot", None)
    cfg.episode_length_s = 100.0
    tw = cfg.commands["twist"]
    tw.resampling_time_range, tw.rel_standing_envs = (1e9, 1e9), 0.0
    cfg.curriculum.pop("standing_envs", None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    policies = []
    for c in ckpts:
        runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device=DEV)
        runner.load(c, load_cfg={"actor": True}, strict=True, map_location=DEV)
        policies.append(runner.get_inference_policy(device=DEV))
    slices = [slice(i * per, (i + 1) * per) for i in range(len(ckpts))]
    u = env.unwrapped
    robot, twist = u.scene["robot"], u.command_manager.get_term("twist")
    trunk = robot.find_bodies(("trunk_base",))[0]
    feet = robot.find_bodies(("ankle_left", "ankle_right"), preserve_order=True)[0]
    mj = u.sim.mj_model
    tb = [i for i in range(mj.nbody) if mj.body(i).name.endswith("trunk_base")][0]
    mass = float(mj.body_subtreemass[mj.body_rootid[tb]])
    dt = u.step_dt
    g = torch.Generator(device=DEV).manual_seed(SEED)

    rows = ROWS * len(ckpts)
    cmd = torch.tensor([r[0] for r in ROWS], dtype=torch.float32).repeat_interleave(REPS, 0).repeat(len(ckpts), 1)
    mode = torch.tensor([list(MODES).index(r[1]) for r in ROWS]).repeat_interleave(REPS).repeat(len(ckpts))
    mag = torch.tensor([r[2] for r in ROWS]).repeat_interleave(REPS).repeat(len(ckpts))
    ang = torch.tensor([r[4] for r in ROWS]).repeat_interleave(REPS).repeat(len(ckpts))
    t_push = PUSH_T + PUSH_JITTER * torch.rand(N, generator=g, device=DEV)
    foot = torch.randint(0, 2, (N,), generator=g, device=DEV)
    k_push = (t_push / dt).round().long()
    k_force = int(round(FORCE_S / dt))
    steps = int(round((PUSH_T + PUSH_JITTER + AFTER) / dt)) + 1

    def set_cmd():
        twist.vel_command_b[:, 0], twist.vel_command_b[:, 1], twist.vel_command_b[:, 2] = cmd[:, 0], 0.0, cmd[:, 1]

    fell_before = torch.zeros(N, dtype=torch.bool)
    fell_after = torch.zeros(N, dtype=torch.bool)
    pushed = torch.zeros(N, dtype=torch.bool)
    u.reset(seed=SEED)
    set_cmd()
    obs = env.get_observations()
    all_ids = torch.arange(N)
    nb = robot.num_bodies
    with torch.inference_mode():
        for k in range(steps):
            set_cmd()
            q = robot.data.root_link_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            dirw = torch.stack([torch.cos(yaw + ang), torch.sin(yaw + ang)], -1)
            now = k == k_push
            if now.any():
                pushed |= now
                kick = now & (mode == 0)
                if kick.any():
                    ids = all_ids[kick]
                    v = robot.data.root_link_vel_w[ids].clone()
                    v[:, :2] += mag[kick, None] * dirw[kick]
                    robot.write_root_link_velocity_to_sim(v, env_ids=ids)
            # sustained forces (shove: trunk, trip: one foot) during [k_push, k_push + k_force)
            active = (k >= k_push) & (k < k_push + k_force) & (mode > 0)
            ending = (k == k_push + k_force) & (mode > 0)
            if active.any() or ending.any():
                F = torch.zeros(N, nb, 3)
                fmag = (mass * mag / FORCE_S)[:, None] * dirw
                sh = active & (mode == 1)
                F[sh, trunk[0], :2] = fmag[sh]
                tr = active & (mode == 2)
                fb = torch.tensor(feet)[foot]
                F[all_ids[tr], fb[tr], :2] = fmag[tr]
                robot.write_external_wrench_to_sim(F, torch.zeros_like(F))
            obs, _, _, _ = env.step(torch.cat([p(obs[s]) for p, s in zip(policies, slices)]))
            up = robot.data.projected_gravity_b[:, 2]
            tilted = (-up < 0.5) | u.termination_manager.get_term("fell_over")   # tilt > 60 deg (the game's fall)
            fell_before |= tilted & ~pushed
            fell_after |= tilted & pushed & ~fell_before
    out = []
    for i in range(len(ckpts)):
        res = []
        for r in range(len(ROWS)):
            s = slice(i * per + r * REPS, i * per + (r + 1) * REPS)
            res.append((fell_after[s].float().mean().item(), fell_before[s].float().mean().item()))
        out.append(res)
    return out, mass


def report(ckpt, res, mass):
    print(f"\npush exam  {ckpt}  ({TASK}, {REPS} robots per row, seed {SEED}, gears "
          f"{'plastic' if os.environ.get('MICRODUCK_PLASTIC_GEARS') else 'metal (default)'}, robot mass {mass:.3f} kg)")
    print("fall rate within 3 s after one disturbance (dv = impulse / mass, m/s); columns fwd/back/left/right")
    for c in CMDS:
        print(f"\ncommand vx {c[0]:.1f} wz {c[1]:.1f}")
        print("| mode | dv | fwd | back | left | right | mean |")
        print("|---|---|---|---|---|---|---|")
        for mode, mags in MODES.items():
            for mag in mags:
                vals = [res[ROWS.index((c, mode, mag, dn, da))][0] for dn, da in DIRS]
                print(f"| {mode} | {mag:.1f} | " + " | ".join(f"{v:.0%}" for v in vals) + f" | {sum(vals) / 4:.0%} |")
    pre = sum(r[1] for r in res) / len(res)
    tot = {m: sum(res[i][0] for i, r in enumerate(ROWS) if r[1] == m) / sum(r[1] == m for r in ROWS) for m in MODES}
    print("\nSUMMARY " + " ".join(f"{m} {v:.1%}" for m, v in tot.items()) + f" | fell before the push {pre:.1%}")


if __name__ == "__main__":
    ckpts = sys.argv[1:]
    with ProcessPoolExecutor(1) as pool:
        out, mass = pool.submit(run, ckpts).result()
    for c, res in zip(ckpts, out):
        report(c, res, mass)
