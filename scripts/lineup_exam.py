"""Line-up + kick exam: scripted approach on the walker, then hand over to the (blind) kick policy.

  uv run scripts/lineup_exam.py <walk.pt> <kick_right.pt> [aim_deg] [--see]   # --see: BallKickSee policy

Each robot gets a ball at a random spot 0.4-1.0 m away (any bearing) and a random target direction.
Phase 1 (walker, <= 25 s): a scripted controller walks around the ball (orbit at R_ORBIT, never through
it) to the pose that puts the ball on the right foot's kick spot, facing target + aim_deg (aim_deg
corrects the kick's measured bias). Phase 2: 1 s standing still. Phase 3: the kick policy, 3 s.
Uses the TRUE ball position (no camera): this grades the skill chain, not perception.
Reports: reached, time, ball pushed during approach, placement error at handover, kick direction error.
"""
import math
import os
import sys

N = 64
R_ORBIT = 0.25            # m, orbit radius around the ball
KICK_SPOT = (0.09, -0.042)  # ball centre in the robot yaw frame for the right-foot kick (ball_kick cfg)
V_MAX, VY_MAX, W_MAX = 0.25, 0.1, 0.6
VX_MIN, VY_MIN, WZ_MIN = 0.1, 0.08, 0.25  # command floors (walker dead zone)
APPROACH_S, SETTLE_S, KICK_S = 25.0, 1.0, 3.0
DONE_POS, DONE_YAW = 0.015, math.radians(5)  # handover tolerance (kick exam: ~1.5 cm keeps it near-straight)


def wrap(a):
    import torch
    return torch.atan2(torch.sin(a), torch.cos(a))


def main(walk_ckpt, kick_ckpt, aim_deg, see=False):
    import torch
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from mjlab_microduck.tasks import mdp
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_env_cfg

    g = torch.Generator().manual_seed(0)
    dist = 0.4 + 0.6 * torch.rand(N, generator=g)
    bearing = (torch.rand(N, generator=g) * 2 - 1) * math.pi
    target = (torch.rand(N, generator=g) * 2 - 1) * math.pi  # world-frame target direction
    aim = target + math.radians(aim_deg)

    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import SEE_NOMINAL, make_microduck_ball_kick_see_env_cfg
    global KICK_SPOT
    if see:
        KICK_SPOT = SEE_NOMINAL
    kick_task = "Mjlab-BallKickSee-Flat-MicroDuck" if see else "Mjlab-BallKick-Flat-MicroDuck"
    cfg = make_microduck_ball_kick_see_env_cfg(play=True) if see else make_microduck_ball_kick_env_cfg(play=True, kick_foot="right")
    cfg.scene.num_envs = N
    cfg.episode_length_s = APPROACH_S + SETTLE_S + KICK_S + 2
    cfg.events.pop("push_robot", None)
    for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") == "push_robot"]:
        del cfg.curriculum[k]

    def place(env, env_ids, **_):  # ball at (dist, bearing) from the robot, at rest
        robot, ball = env.scene["robot"], env.scene["ball"]
        root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
        i = env_ids.cpu()
        pose = torch.zeros(len(env_ids), 7, device=env.device)
        pose[:, 0] = root[:, 0] + (dist[i] * torch.cos(bearing[i])).to(env.device)
        pose[:, 1] = root[:, 1] + (dist[i] * torch.sin(bearing[i])).to(env.device)
        pose[:, 2] = env.scene.terrain.env_origins[env_ids, 2] + 0.035
        pose[:, 3] = 1.0
        ball.write_root_link_pose_to_sim(pose, env_ids)
        ball.write_root_link_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids)

    cfg.events["reset_ball"].func, cfg.events["reset_ball"].params = place, {}
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    pols = []
    for ckpt, task in ((walk_ckpt, "Mjlab-Velocity-Flat-MicroDuck"), (kick_ckpt, kick_task)):
        r = load_runner_cls("Mjlab-BallKick-Flat-MicroDuck")(env, asdict(load_rl_cfg(task)), device="cpu")
        r.load(ckpt, load_cfg={"actor": True}, strict=False, map_location="cpu")
        pols.append(r.get_inference_policy(device="cpu"))
    walk, kick = pols
    u = env.unwrapped
    robot, ball, tm = u.scene["robot"], u.scene["ball"], u.termination_manager
    twist = u.command_manager.get_term("twist")
    twist.cfg.resampling_time_range = (1e9, 1e9)
    u.reset(seed=0)
    obs = env.get_observations()
    ball0 = ball.data.root_link_pos_w[:, :2].clone()

    phase = torch.zeros(N, dtype=torch.long)  # 0 approach, 1 settle, 2 kick
    t_phase = torch.zeros(N)
    t_reach = torch.full((N,), float("nan"))
    fell = torch.zeros(N, dtype=torch.bool)
    hand_err = torch.full((N, 3), float("nan"))  # ball fwd/lat error vs kick spot (m), yaw error (rad)
    push = torch.zeros(N)
    ball_at_kick = torch.zeros(N, 2)
    gx, gy = torch.cos(aim), torch.sin(aim)
    steps = int((APPROACH_S + SETTLE_S + KICK_S) * 50)
    with torch.inference_mode():
        for t in range(steps):
            p = robot.data.root_link_pos_w[:, :2]
            q = robot.data.root_link_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            b = ball.data.root_link_pos_w[:, :2]
            # goal pose: ball on the kick spot while facing aim
            sx, sy = KICK_SPOT
            goal = torch.stack([b[:, 0] - (gx * sx - gy * sy), b[:, 1] - (gy * sx + gx * sy)], 1)
            # orbit: in the ball frame (x along aim), stay on the circle until behind the ball
            rel = p - b
            xr, yr = rel[:, 0] * gx + rel[:, 1] * gy, -rel[:, 0] * gy + rel[:, 1] * gx
            phi = torch.atan2(yr, xr)  # pi = directly behind the ball
            behind = (xr < -0.12) & (yr.abs() < 0.08 + 0.4 * (-xr - 0.12))
            side = torch.where(yr >= 0, 1.0, -1.0)
            phi_w = phi + side * 0.6  # step 35 deg along the circle towards behind
            r_w = torch.clamp(rel.norm(dim=1), min=R_ORBIT)
            orb = torch.stack([b[:, 0] + r_w * (gx * torch.cos(phi_w) - gy * torch.sin(phi_w)),
                               b[:, 1] + r_w * (gy * torch.cos(phi_w) + gx * torch.sin(phi_w))], 1)
            wpt = torch.where(behind[:, None], goal, orb)
            d = wpt - p
            near = (goal - p).norm(dim=1) < 0.12
            face = torch.where(near, aim, torch.atan2(d[:, 1], d[:, 0]))
            e_yaw = wrap(face - yaw)
            dbx, dby = torch.cos(yaw) * d[:, 0] + torch.sin(yaw) * d[:, 1], -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]
            # The walker barely moves below ~0.1 m/s (walk exam: 0.1 -> 0.06), so a plain P-controller stalls
            # short of the goal. Floor each command at what the walker answers to until inside tolerance.
            vx = torch.clamp(1.5 * dbx, -0.1, V_MAX) * torch.clamp(1 - e_yaw.abs() / 1.2, min=0)
            vy = torch.clamp(1.5 * dby, -VY_MAX, VY_MAX)
            wz = torch.clamp(2.0 * e_yaw, -W_MAX, W_MAX)
            vx = torch.where(dbx.abs() > 0.008, torch.sign(vx) * torch.clamp(vx.abs(), min=VX_MIN), 0.0)
            vy = torch.where(dby.abs() > 0.008, torch.sign(vy) * torch.clamp(vy.abs(), min=VY_MIN), 0.0)
            wz = torch.where(e_yaw.abs() > math.radians(3), torch.sign(wz) * torch.clamp(wz.abs(), min=WZ_MIN), 0.0)
            # handover check
            bl = b - p
            bfx, bfy = torch.cos(yaw) * bl[:, 0] + torch.sin(yaw) * bl[:, 1], -torch.sin(yaw) * bl[:, 0] + torch.cos(yaw) * bl[:, 1]
            err = torch.stack([bfx - sx, bfy - sy, wrap(aim - yaw)], 1)
            arrived = (phase == 0) & (err[:, :2].norm(dim=1) < DONE_POS) & (err[:, 2].abs() < DONE_YAW)
            timeout = (phase == 0) & (t_phase >= APPROACH_S)
            t_reach = torch.where(arrived, t / 50, t_reach)
            go = arrived | timeout
            phase, t_phase = torch.where(go, 1, phase), torch.where(go, 0.0, t_phase)
            to_kick = (phase == 1) & (t_phase >= SETTLE_S)
            hand_err = torch.where(to_kick[:, None], err, hand_err)
            push = torch.where(to_kick, (b - ball0).norm(dim=1), push)
            ball_at_kick = torch.where(to_kick[:, None], b, ball_at_kick)
            phase, t_phase = torch.where(to_kick, 2, phase), torch.where(to_kick, 0.0, t_phase)
            if see:  # the ball estimate is taken at handover (noisy, ±1 cm), zero while the walker drives
                if not hasattr(u, "_kick_ball_est"):
                    u._kick_ball_est = torch.zeros(N, 2)
                est = torch.where(to_kick[:, None], err[:, :2] + torch.randn(N, 2) * 0.01, u._kick_ball_est)
                u._kick_ball_est = torch.where((phase == 2)[:, None], est, 0.0)

            moving = phase == 0
            twist.vel_command_b[:, 0] = torch.where(moving, vx, 0.0)
            twist.vel_command_b[:, 1] = torch.where(moving, vy, 0.0)
            twist.vel_command_b[:, 2] = torch.where(moving, wz, 0.0)
            obs = obs.clone() if hasattr(obs, "clone") else obs
            a = torch.where((phase == 2)[:, None], kick(obs), walk(obs))
            obs, _, _, _ = env.step(a)
            fell |= tm.get_term("fell_over")
            t_phase += 1 / 50

    b_end = ball.data.root_link_pos_w[:, :2]
    kd = b_end - ball_at_kick
    kdir = wrap(torch.atan2(kd[:, 1], kd[:, 0]) - target)
    ok = ~fell & ~torch.isnan(t_reach)
    kicked = ~fell & (kd.norm(dim=1) > 0.3)  # every robot kicks after its approach (reached or timed out)
    deg = torch.rad2deg
    print(f"\nline-up + kick exam  walk={walk_ckpt}  kick={kick_ckpt}  aim {aim_deg:+.0f} deg  ({N} robots)")
    print(f"reached the kick pose: {(~torch.isnan(t_reach)).float().mean():.0%}  in {t_reach[ok].mean():.1f} s mean "
          f"(tolerance {DONE_POS * 100:.1f} cm / {math.degrees(DONE_YAW):.0f} deg)   falls: {fell.float().mean():.0%}")
    print(f"ball pushed during approach: median {push[~fell].median() * 100:.1f} cm, >5 cm in {(push[~fell] > 0.05).float().mean():.0%}")
    he = hand_err[~fell]
    print(f"placement at kick, ALL robots incl. timeouts (1 s settle): fwd {he[:, 0].abs().mean() * 100:.1f} cm, "
          f"lat {he[:, 1].abs().mean() * 100:.1f} cm, yaw {deg(he[:, 2].abs().mean()):.1f} deg (mean |err|)")
    print(f"kick (all robots): moved the ball in {kicked.float().mean():.0%}; direction vs target "
          f"{deg(kdir[kicked].mean()):+.1f} ± {deg(kdir[kicked].std()):.1f} deg, within 10 deg: "
          f"{(deg(kdir[kicked]).abs() <= 10).float().mean():.0%}, within 20 deg: {(deg(kdir[kicked]).abs() <= 20).float().mean():.0%}")


if __name__ == "__main__":
    os.nice(10)
    import torch
    torch.set_num_threads(4)
    import mjlab_microduck.tasks  # noqa: F401
    args = [a for a in sys.argv[1:] if a != "--see"]
    walk, kick, *aim = args
    main(walk, kick, float(aim[0]) if aim else 8.0, see="--see" in sys.argv)
