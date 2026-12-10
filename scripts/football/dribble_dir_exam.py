"""Direction exam for Mjlab-DribbleDir: "move the ball toward world direction X at 0.2 m/s".

  .venv-metal/bin/python scripts/football/dribble_dir_exam.py <ckpt.pt> [<ckpt.pt> ...]    # EXAM_REPS / EXAM_SEED as skill_exam

Each row = one target direction relative to where the robot faces at the start (0° = straight ahead, 180° = behind),
EXAM_REPS robots, 15 s, no pushes. Per row:
  ball speed along target  mean over the last 8 s, while the robot still has the ball (asked 0.2)
  ball net / 15 s          ball displacement along the target over the whole run (m)
  faces in                 seconds until the robot first faces within 20° of the target (— = never)
  kept, falls              share of robots that never lost the ball (> 1 m) / fell
  in view                  share of time the ball is inside the camera image (the free head tracks it)
All checkpoints share one simulation (each policy drives its own slice), like skill_exam.
"""
import math
import os
import sys

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

REPS = int(os.environ.get("EXAM_REPS", 16))
SEED = int(os.environ.get("EXAM_SEED", 0))
TASK = "Mjlab-DribbleDir-Flat-MicroDuck"
OFFSETS_DEG = [0, 45, -45, 90, -90, 135, -135, 180]
SPEED, STEPS, LAST = 0.2, 750, 400  # 15 s; ball speed graded over the last 8 s
FACE_TOL = math.radians(20)


def main(ckpts):
    os.nice(10)
    from dataclasses import asdict

    import torch

    use_exam_device()
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.lab_api.math import wrap_to_pi
    from mjlab_microduck.tasks import mdp

    rows = len(OFFSETS_DEG)
    per = REPS * rows
    N = per * len(ckpts)
    off = torch.tensor([math.radians(o) for o in OFFSETS_DEG]).repeat_interleave(REPS).repeat(len(ckpts))

    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = N
    cfg.sim.njmax = 150
    cfg.events.pop("push_robot", None)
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
    robot, ball, tm = u.scene["robot"], u.scene["ball"], u.termination_manager
    twist = u.command_manager.get_term("twist")

    u.reset(seed=SEED)
    torch.manual_seed(SEED)
    target = wrap_to_pi(robot.data.heading_w.clone() + off)
    d = torch.stack((torch.cos(target), torch.sin(target)), 1)

    def set_cmd():
        twist.is_standing_env[:] = False
        twist._target_heading_w[:] = target
        twist._speed[:] = SPEED
        twist._update_command()

    set_cmd()
    obs = env.get_observations()
    alive = torch.ones(N, dtype=torch.bool)
    fell, lost = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
    b0 = ball.data.root_link_pos_w[:, :2].clone()
    net = torch.zeros(N)
    face_t = torch.full((N,), float("nan"))
    v_sum, n = torch.zeros(N), torch.zeros(N)
    vis, nvis = torch.zeros(N), torch.zeros(N)
    with torch.inference_mode():
        for t in range(STEPS):
            set_cmd()
            obs, _, _, _ = env.step(torch.cat([p(obs[s]) for p, s in zip(policies, slices)]))
            fell |= alive & tm.get_term("fell_over")
            lost |= alive & tm.get_term("ball_lost")
            alive &= ~(fell | lost)
            pos = ball.data.root_link_pos_w[:, :2]
            net = torch.where(alive, ((pos - b0) * d).sum(1), net)  # frozen at the moment a robot drops out
            facing = wrap_to_pi(target - robot.data.heading_w).abs() < FACE_TOL
            vis += alive.float() * mdp.dribble_ball_in_camera_view(u).float()
            nvis += alive.float()
            face_t = torch.where(torch.isnan(face_t) & facing & alive, torch.tensor((t + 1) * u.step_dt), face_t)
            if t >= STEPS - LAST:
                m = alive.float()
                v_sum += m * (ball.data.root_link_lin_vel_w[:, :2] * d).sum(1)
                n += m
    v = v_sum / n.clamp(min=1)

    for k, c in enumerate(ckpts):
        print(f"\ndirection exam  {c}  ({REPS} robots per row, seed {SEED}, {STEPS * u.step_dt:.0f} s, asked {SPEED} m/s)")
        print(f"{'target':>7} {'ball speed along':>17} {'ball net':>9} {'faces in':>9} {'kept':>5} {'falls':>6} {'in view':>8}")
        for i, o in enumerate(OFFSETS_DEG):
            s = slice(k * per + i * REPS, k * per + (i + 1) * REPS)
            vs, ft = v[s][n[s] > 0], face_t[s]
            ft_ok = ft[~torch.isnan(ft)]
            face = f"{ft_ok.median().item():5.1f} s" + ("" if len(ft_ok) == REPS else f" ({len(ft_ok)}/{REPS})") if len(ft_ok) else "—"
            sp = f"{vs.mean().item():+.2f} ±{2 * vs.std().item() / max(len(vs), 1) ** 0.5:.2f}" if len(vs) > 1 else "—"
            print(f"{o:+6d}° {sp:>17} {net[s].mean().item():+8.2f}m {face:>9} {1 - (lost[s] | fell[s]).float().mean().item():5.0%}"
                  f" {fell[s].float().mean().item():6.0%} {vis[s].sum().item() / max(nvis[s].sum().item(), 1):8.0%}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
