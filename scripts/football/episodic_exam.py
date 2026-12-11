"""Exam for the one-shot skills: kick and get-up (CPU, headless, niced).

  uv run scripts/football/episodic_exam.py kick <ckpt.pt> right|left
  uv run scripts/football/episodic_exam.py kick-see <ckpt.pt>          # BallKickSee (right foot, sees the ball offset)
  uv run scripts/football/episodic_exam.py kick-aim <ckpt.pt> [--walk]  # BallKickAim rows (ball error + aim); --walk: every
                                                               # robot starts from a recorded walker handover state
                                                               # (KICK_BANK=<file.pt>: another bank than AIM_BANK)
  uv run scripts/football/episodic_exam.py getup <ckpt.pt>

kick:  the ball is placed off its trained spot by a fixed error per row (the line-up error a scripted
       approach would leave). Per row: ball travel, direction error vs the robot's heading, falls.
       A row passes at |direction error| <= 10 deg, travel >= 0.5 m, no falls.
getup: robots start face-down / face-up / sitting. Per row: share standing at the end
       (trunk z >= 0.10 m and upright within 25 deg) and the mean time until first standing.
Pushes are off: this grades the skill, not robustness.
"""
import math
import os
import sys

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

REPS = 16
KICK_ROWS = [(0.0, 0.0), (0.015, 0.0), (-0.015, 0.0), (0.0, 0.015), (0.0, -0.015),
             (0.0, 0.03), (0.0, -0.03), (0.03, 0.0)]  # ball error (forward, left) in metres
SEE_ROWS = [(0.0, 0.0), (0.025, 0.0), (-0.025, 0.0), (0.0, 0.02), (0.0, -0.02), (0.0, 0.04), (0.0, -0.04),
            (0.02, 0.03), (-0.02, -0.03)]  # BallKickSee's trained range: ±2.5 cm forward, ±4 cm sideways
AIM_ROWS = [(ex, ey, 0.0) for ex, ey in SEE_ROWS] + [(0.0, 0.0, 15.0), (0.0, 0.0, -15.0), (0.0, -0.04, 15.0),
                                                      (0.0, 0.04, -15.0)]  # + aim (deg, + = left)
GETUP_ROWS = ["face_down", "face_up", "sitting"]
KICK_STEPS, GETUP_STEPS = 240, 290  # just under the 5 s / 6 s episodes (no auto-reset mid-measure)
STAND_Z, STAND_TILT = 0.10, math.radians(25)


def make_env(cfg, n):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    cfg.scene.num_envs = n
    cfg.events.pop("push_robot", None)
    for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") == "push_robot"]:
        del cfg.curriculum[k]
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))


def load_policy(env, task, ckpt):
    from dataclasses import asdict
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device=DEV)
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=DEV)
    return runner.get_inference_policy(device=DEV)


def kick(ckpt, foot, see=False, aim=False, walk=False):
    import torch
    from mjlab_microduck.tasks import mdp
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_env_cfg
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_see_env_cfg
    rows = AIM_ROWS if aim else SEE_ROWS if see else KICK_ROWS
    task = "Mjlab-BallKickSee-Flat-MicroDuck" if see else "Mjlab-BallKick-Flat-MicroDuck"
    err = torch.tensor([r[:2] for r in rows]).repeat_interleave(REPS, 0)  # (N, 2) per-robot placement error
    if aim:
        from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_aim_env_cfg
        task = "Mjlab-BallKickAim-Flat-MicroDuck"
        cfg = make_microduck_ball_kick_aim_env_cfg(play=True, walk_start=walk)
        if walk:
            cfg.events["walk_start"].params["prob"] = 1.0
            if os.environ.get("KICK_BANK"):  # another handover bank than the cfg's AIM_BANK (repo-relative or absolute)
                cfg.events["walk_start"].params["bank_path"] = os.environ["KICK_BANK"]
        aim_rad = torch.deg2rad(torch.tensor([r[2] for r in rows])).repeat_interleave(REPS, 0)

        def fixed_aim(env, env_ids, **_):  # this robot's row aim instead of a random one
            mdp.kick_aim_reset(env, env_ids, aim_range_deg=0.0)
            a = aim_rad[env_ids.cpu()].to(env.device)
            env._kick_aim[env_ids] = a
            kd = mdp._ball_kick_dir(env)
            x, y = kd[env_ids, 0].clone(), kd[env_ids, 1].clone()
            kd[env_ids, 0], kd[env_ids, 1] = torch.cos(a) * x - torch.sin(a) * y, torch.sin(a) * x + torch.cos(a) * y
        cfg.events["kick_aim"].func, cfg.events["kick_aim"].params = fixed_aim, {}
    else:
        cfg = make_microduck_ball_kick_see_env_cfg(play=True) if see else make_microduck_ball_kick_env_cfg(play=True, kick_foot=foot)
    p = cfg.events["reset_ball"].params
    nominal = p["offset"]

    def place(env, env_ids, **_):  # trained spot + this robot's fixed error, no random noise
        mdp.reset_ball_in_front_of_foot(env, env_ids, offset=nominal, noise_xy=0.0, ball_radius=p["ball_radius"])
        ball, robot = env.scene["ball"], env.scene["robot"]
        root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
        bq = env.sim.data.qpos[env_ids][:, ball.indexing.free_joint_q_adr]
        qw, qx, qy, qz = root[:, 3], root[:, 4], root[:, 5], root[:, 6]
        yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        e = err[env_ids.cpu()].to(env.device)
        pose = bq[:, :7].clone()
        pose[:, 0] += torch.cos(yaw) * e[:, 0] - torch.sin(yaw) * e[:, 1]
        pose[:, 1] += torch.sin(yaw) * e[:, 0] + torch.cos(yaw) * e[:, 1]
        ball.write_root_link_pose_to_sim(pose, env_ids)

    cfg.events["reset_ball"].func, cfg.events["reset_ball"].params = place, {}
    env = make_env(cfg, len(err))
    policy = load_policy(env, task, ckpt)
    u = env.unwrapped
    ball, tm = u.scene["ball"], u.termination_manager
    u.reset(seed=0)
    obs = env.get_observations()
    start = ball.data.root_link_pos_w[:, :2].clone()
    kdir = mdp._ball_kick_dir(u).clone()
    fell = torch.zeros(len(err), dtype=torch.bool)
    with torch.inference_mode():
        for _ in range(KICK_STEPS):
            obs, _, _, _ = env.step(policy(obs))
            fell |= tm.get_term("fell_over")
            if not fell.any():
                end = ball.data.root_link_pos_w[:, :2].clone()
            else:  # a fallen robot resets its ball: freeze that robot's end point
                end = torch.where(fell[:, None], end, ball.data.root_link_pos_w[:, :2])
    robot = u.scene["robot"]
    crouched = ~fell & ((robot.data.root_link_pos_w[:, 2] < 0.10) |
                        (robot.data.projected_gravity_b[:, 2] > -math.cos(math.radians(15))))
    d = end - start
    travel = d.norm(dim=1)
    ang = torch.rad2deg(torch.atan2(kdir[:, 0] * d[:, 1] - kdir[:, 1] * d[:, 0], (kdir * d).sum(1)))
    print(f"\nkick exam  {ckpt}  foot={foot}  ({REPS} robots per row, {KICK_STEPS / 50:.1f} s, no pushes"
          f"{', walker-handover starts from ' + os.environ.get('KICK_BANK', 'AIM_BANK') if walk else ''})")
    print(f"{'ball error fwd/left':>20} {'aim':>5} {'travel':>8} {'dir err (+=left)':>17} {'|err| max':>9} {'falls':>6} {'crouched':>8}  result")
    ok_all = True
    for i, (ex, ey, *ad) in enumerate(rows):
        s = slice(i * REPS, (i + 1) * REPS)
        t, a, f = travel[s].mean().item(), ang[s], fell[s].float().mean().item()
        c = crouched[s].float().mean().item()
        ok = a.abs().max().item() <= 10 and travel[s].min().item() >= 0.5 and f == 0
        ok_all &= ok
        print(f"{ex * 100:+8.1f} / {ey * 100:+4.1f} cm {(ad or [0.0])[0]:+4.0f}° {t:7.2f}m {a.mean().item():+9.1f} ± {a.std().item():4.1f}° "
              f"{a.abs().max().item():8.1f}° {f:6.0%} {c:8.0%}  {'pass' if ok else 'FAIL'}")
    print(f"KICK {'PASSED' if ok_all else 'FAILED'} (|dir err| <= 10 deg, travel >= 0.5 m, no falls)")


def getup(ckpt):
    import torch
    from mjlab.tasks.registry import load_env_cfg
    task = "Mjlab-StandUp-Flat-MicroDuck"
    print(f"\ngetup exam  {ckpt}  ({REPS} robots per row, {GETUP_STEPS / 50:.1f} s, no pushes)")
    print(f"{'start':>10} {'standing at end':>16} {'time to stand':>14}")
    for mode in GETUP_ROWS:
        cfg = load_env_cfg(task, play=True)
        cfg.curriculum.pop("ground_state_mix", None)
        cfg.events["set_ground_state"].params.update(
            {k: float(k == f"{mode}_prob") for k in ("face_down_prob", "face_up_prob", "sitting_prob", "standing_prob")})
        env = make_env(cfg, REPS)
        policy = load_policy(env, task, ckpt)
        u = env.unwrapped
        robot = u.scene["robot"]
        u.reset(seed=0)
        obs = env.get_observations()
        z0, gz0 = robot.data.root_link_pos_w[:, 2].mean().item(), robot.data.projected_gravity_b[:, 2].mean().item()
        first = torch.full((REPS,), float("nan"))
        with torch.inference_mode():
            for t in range(GETUP_STEPS):
                obs, _, _, _ = env.step(policy(obs))
                up = (robot.data.root_link_pos_w[:, 2] >= STAND_Z) & \
                     (robot.data.projected_gravity_b[:, 2] <= -math.cos(STAND_TILT))
                first = torch.where(torch.isnan(first) & up, torch.tensor(t / 50), first)
        print(f"{mode:>10} (start z {z0:.3f} m, gravity_z {gz0:+.2f}) {up.float().mean().item():15.0%} "
              f"{first[~torch.isnan(first)].mean().item() if (~torch.isnan(first)).any() else float('nan'):12.1f} s")
        env.close()


if __name__ == "__main__":
    os.nice(10)
    use_exam_device()
    import torch
    torch.set_num_threads(4)
    import mjlab_microduck.tasks  # noqa: F401
    skill, ckpt, *rest = sys.argv[1:]
    if skill == "getup":
        getup(ckpt)
    else:
        kick(ckpt, "right" if skill != "kick" or not rest else rest[0], see=skill == "kick-see",
             aim=skill == "kick-aim", walk="--walk" in rest)
