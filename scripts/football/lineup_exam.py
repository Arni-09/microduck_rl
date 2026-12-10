"""Line-up + kick exam: scripted approach on the walker, then hand over to the (blind) kick policy.

  uv run scripts/football/lineup_exam.py <walk.pt> <kick_right.pt> [aim_deg] [--see] [--detector]   # --see: BallKickSee policy

Each robot gets a ball at a random spot 0.4-1.0 m away (any bearing) and a random target direction.
Phase 1 (walker, <= 25 s): a scripted controller walks around the ball (orbit at R_ORBIT, never through
it) to the pose that puts the ball on the right foot's kick spot, facing target + aim_deg (aim_deg
corrects the kick's measured bias). Phase 2: 1 s standing still. Phase 3: the kick policy, 3 s.
Uses the TRUE ball position (no camera): this grades the skill chain, not perception.
--detector: the approach controller (and the --see handover estimate) use the orange-ball detector of
ball_detector.py on the GC2093 head camera instead (640x360, every robot at DET_HZ, result applied
DET_LAT_STEPS later, held in the world frame between detections = dead reckoning with perfect odometry).
Until the first sighting the robot turns in place (head HOME: balls start >= 0.4 m, HOME sees the floor from
~0.43 m). Head: CLOSE_HEAD once the estimate is < 0.45 m (back to HOME > 0.55 m) and for the first half of
the settle; HOME otherwise.
Reports: reached, time, ball pushed during approach, placement error at handover, kick direction error.
--pass=<deg>: a PASS instead of a ball at rest. The ball rolls in from a passer 0.4-1.0 m away at bearing within
±deg of the robot's heading (mdp.reset_pass_ball: Pass-env rolling ball, μ_roll 0.002-0.006, arrives at 0-0.2 m/s
at the feet), and the target is back toward the passer (± 5°). The robot faces the passer until the ball has
stopped (< 5 cm/s), then lines up and kicks as above, except that a robot already behind the ball (it faces the
passer with the ball at its toes) steps straight to the kick pose instead of orbiting. Graded: kicked back within 20° of the passer, time to kick.
"""
import math
import os
import sys

from exam_device import DEV, use_exam_device  # noqa: E402  first: EXAM_DEVICE=cuda pins the process to GPU0

N = int(os.environ.get("LINEUP_N", 64))
SEED = int(os.environ.get("LINEUP_SEED", 0))
RECORD = os.environ.get("RECORD_HANDOVER")
R_ORBIT = 0.25            # m, orbit radius around the ball
KICK_SPOT = (0.09, -0.042)  # ball centre in the robot yaw frame for the right-foot kick (ball_kick cfg)
V_MAX, VY_MAX, W_MAX = 0.25, 0.1, 0.6
VX_MIN, VY_MIN, WZ_MIN = 0.1, 0.08, 0.25  # command floors (walker dead zone)
APPROACH_S, SETTLE_S, KICK_S = float(os.environ.get("LINEUP_APPROACH_S", 25.0)), 1.0, 3.0
DONE_POS, DONE_YAW = float(os.environ.get("DONE_POS", 0.015)), math.radians(5)  # handover tolerance (kick exam: ~1.5 cm keeps it near-straight)
DET_HZ, DET_LAT_STEPS = 10, 3   # --detector: frame rate, latency (3 steps = 60 ms)
CLOSE_HEAD = (0.15, 1.15)       # Δneck_pitch, Δhead_pitch from HOME: ball 8 cm-1 m in view (camera_view.py)
from mjlab_microduck import layout  # noqa: E402
HEAD_OBS = slice(layout.OBS["head_pose"][0], layout.OBS["head_pose"][0] + 2)  # head command [neck, head, ...]: first two


def wrap(a):
    import torch
    return torch.atan2(torch.sin(a), torch.cos(a))


def main(walk_ckpt, kick_ckpt, aim_deg, see=False, detector=False, pass_deg=None):
    import torch
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    from mjlab_microduck.tasks import mdp
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_env_cfg

    g = torch.Generator().manual_seed(SEED)  # CPU stream on every EXAM_DEVICE: the same placements on CPU and GPU
    dist = 0.4 + 0.6 * torch.rand(N, generator=g, device="cpu")
    bearing = (torch.rand(N, generator=g, device="cpu") * 2 - 1) * math.pi
    target = ((torch.rand(N, generator=g, device="cpu") * 2 - 1) * math.pi).to(DEV)  # world-frame target direction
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
    if pass_deg is not None:
        import dataclasses
        from mjlab_microduck.robot.microduck_constants import MICRODUCK_BALL_CFG
        from mjlab_microduck.tasks.microduck_dribble_env_cfg import _rolling_ball_spec
        cfg.scene.entities["ball"] = dataclasses.replace(MICRODUCK_BALL_CFG, spec_fn=_rolling_ball_spec)
        cfg.events["reset_ball"].func = mdp.reset_pass_ball
        cfg.events["reset_ball"].params = {"dist": (0.4, 1.0), "bearing_deg": pass_deg, "arrive_speed": (0.0, 0.2)}
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    pols = []
    for ckpt, task in ((walk_ckpt, "Mjlab-Velocity-Flat-MicroDuck"), (kick_ckpt, kick_task)):
        r = load_runner_cls("Mjlab-BallKick-Flat-MicroDuck")(env, asdict(load_rl_cfg(task)), device=DEV)
        r.load(ckpt, load_cfg={"actor": True}, strict=False, map_location=DEV)
        pols.append(r.get_inference_policy(device=DEV))
    walk, kick = pols
    u = env.unwrapped
    robot, ball, tm = u.scene["robot"], u.scene["ball"], u.termination_manager
    twist = u.command_manager.get_term("twist")
    twist.cfg.resampling_time_range = (1e9, 1e9)
    if pass_deg is not None:  # rolling friction per robot (read by reset_pass_ball), then re-roll the passes
        fr, gid = u.sim.model.geom_friction, ball.indexing.geom_ids[0]
        assert fr.dim() == 3, "geom_friction not per-env"
        fr[:, gid, 2] = torch.empty(N, device="cpu").uniform_(mdp.PASS_ROLL_MU[0], mdp.PASS_ROLL_MU[-1], generator=g).to(DEV)
    u.reset(seed=SEED)
    if pass_deg is not None:
        target = mdp._pass_state(u)["target_w"].clone()
        aim = target + math.radians(aim_deg)
    obs = env.get_observations()
    assert obs["actor"].shape[1] == layout.OBS_LEN
    if detector:
        import numpy as np
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from ball_detector import Cam, detect_ball
        from camera_view import CAMS, to_world, yaw_frame
        cam = Cam(u.sim.mj_model, scale=0.5, seg=False)
        est_w = torch.full((N, 2), float("nan"))  # held ball estimate, world xy
        pend, pend_ok = torch.full((N, 2), float("nan")), torch.zeros(N, dtype=torch.bool)
        seen, close = torch.zeros(N, dtype=torch.bool), torch.zeros(N, dtype=torch.bool)
        t_seen = torch.full((N,), float("nan"))
        est_err_kick = torch.full((N,), float("nan"))
        det_rows = []  # (true dist, centre in frame, detected, |err| m, blob at edge, close head, phase)
        frames, t_render = 0, 0.0
    fell_phase = torch.full((N,), -1)
    t_stop = torch.full((N,), float("nan"))  # --pass: when the incoming ball first slows below 5 cm/s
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
    bank = []  # RECORD_HANDOVER: robot states handed to the kick
    with torch.inference_mode():
        for t in range(steps):
            p = robot.data.root_link_pos_w[:, :2]
            q = robot.data.root_link_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            b = ball.data.root_link_pos_w[:, :2]
            b_ctl = b
            if detector:
                period = 50 // DET_HZ
                if t % period == DET_LAT_STEPS:  # the frame captured DET_LAT_STEPS ago arrives
                    est_w = torch.where(pend_ok[:, None], pend, est_w)
                    t_seen = torch.where(pend_ok & ~seen, t / 50, t_seen)
                    seen |= pend_ok
                if t % period == 0:
                    import time
                    t0 = time.perf_counter()
                    qpos = u.sim.data.qpos.cpu().numpy()
                    pend_ok[:] = False
                    for i in torch.nonzero((phase < 2) & ~fell).flatten().tolist():
                        cam.set(qpos[i])
                        img, _ = cam.render()
                        o, det = detect_ball(img, cam.d, cam.c, cam.root)
                        truth, uv_t, _ = cam.truth()
                        inf = uv_t is not None and 0 <= uv_t[0] < CAMS["gc2093"][0] and 0 <= uv_t[1] < CAMS["gc2093"][1]
                        if o[2]:
                            origin, yw = yaw_frame(cam.d, cam.root)
                            pend[i] = torch.as_tensor(to_world(o[:2], origin, yw)[0], dtype=torch.float32)
                            pend_ok[i] = True
                        det_rows.append((float(np.linalg.norm(truth)), inf, bool(o[2]),
                                         float(np.linalg.norm(o[:2] - truth)) if o[2] else math.nan,
                                         bool(det and det[3]), bool(close[i]), int(phase[i])))
                        frames += 1
                    t_render += time.perf_counter() - t0
                b_ctl = est_w
            # goal pose: ball on the kick spot while facing aim
            sx, sy = KICK_SPOT
            goal = torch.stack([b_ctl[:, 0] - (gx * sx - gy * sy), b_ctl[:, 1] - (gy * sx + gx * sy)], 1)
            # orbit: in the ball frame (x along aim), stay on the circle until behind the ball
            rel = p - b_ctl
            xr, yr = rel[:, 0] * gx + rel[:, 1] * gy, -rel[:, 0] * gy + rel[:, 1] * gx
            phi = torch.atan2(yr, xr)  # pi = directly behind the ball
            behind = (xr < -0.12) & (yr.abs() < 0.08 + 0.4 * (-xr - 0.12))
            if pass_deg is not None:  # received facing the passer, ball at the toes: side-step onto the spot, no orbit
                behind |= (xr < -0.03) & (yr.abs() < 0.08)
            side = torch.where(yr >= 0, 1.0, -1.0)
            phi_w = phi + side * 0.6  # step 35 deg along the circle towards behind
            r_w = torch.clamp(rel.norm(dim=1), min=R_ORBIT)
            orb = torch.stack([b_ctl[:, 0] + r_w * (gx * torch.cos(phi_w) - gy * torch.sin(phi_w)),
                               b_ctl[:, 1] + r_w * (gy * torch.cos(phi_w) + gx * torch.sin(phi_w))], 1)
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
            if detector:  # not seen yet: turn in place to find the ball
                vx, vy, wz = torch.where(seen, vx, 0.0), torch.where(seen, vy, 0.0), torch.where(seen, wz, W_MAX)

            def spot_err(bw):  # ball vs kick spot in the robot yaw frame (m), yaw vs aim (rad)
                bl = bw - p
                bfx, bfy = torch.cos(yaw) * bl[:, 0] + torch.sin(yaw) * bl[:, 1], -torch.sin(yaw) * bl[:, 0] + torch.cos(yaw) * bl[:, 1]
                return torch.stack([bfx - sx, bfy - sy, wrap(aim - yaw)], 1)
            err, err_ctl = spot_err(b), spot_err(b_ctl)  # truth (graded) / what the robot believes (decides)
            arrived = (phase == 0) & (err_ctl[:, :2].norm(dim=1) < DONE_POS) & (err_ctl[:, 2].abs() < DONE_YAW)
            timeout = (phase == 0) & (t_phase >= APPROACH_S)
            t_reach = torch.where(arrived, t / 50, t_reach)
            go = arrived | timeout
            phase, t_phase = torch.where(go, 1, phase), torch.where(go, 0.0, t_phase)
            to_kick = (phase == 1) & (t_phase >= SETTLE_S)
            hand_err = torch.where(to_kick[:, None], err, hand_err)
            push = torch.where(to_kick, (b - ball0).norm(dim=1), push)
            ball_at_kick = torch.where(to_kick[:, None], b, ball_at_kick)
            phase, t_phase = torch.where(to_kick, 2, phase), torch.where(to_kick, 0.0, t_phase)
            if RECORD:
                for m in (go & ~fell, to_kick & ~fell):
                    if m.any():
                        bank.append(mdp.robot_state_for_bank(u, torch.nonzero(m).flatten()).cpu())
                if ((phase == 2) | fell).all():
                    break
            if see:  # the ball estimate is taken at handover (noisy, ±1 cm), zero while the walker drives
                if not hasattr(u, "_kick_ball_est"):
                    u._kick_ball_est = torch.zeros(N, 2)
                hand = err_ctl[:, :2] if detector else err[:, :2] + torch.randn(N, 2) * 0.01
                est = torch.where(to_kick[:, None], hand, u._kick_ball_est)
                u._kick_ball_est = torch.where((phase == 2)[:, None], est, 0.0)

            if pass_deg is not None:  # receive: face the passer while the ball is still rolling
                rolling = ball.data.root_link_lin_vel_w[:, :2].norm(dim=1) > 0.05
                t_stop = torch.where(~rolling & t_stop.isnan(), t / 50, t_stop)
                ew = wrap(target - yaw)
                wz_r = torch.where(ew.abs() > math.radians(3), torch.sign(ew) * torch.clamp((2.0 * ew).abs(), WZ_MIN, W_MAX), 0.0)
                vx, vy, wz = torch.where(rolling, 0.0, vx), torch.where(rolling, 0.0, vy), torch.where(rolling, wz_r, wz)
            moving = phase == 0
            twist.vel_command_b[:, 0] = torch.where(moving, vx, 0.0)
            twist.vel_command_b[:, 1] = torch.where(moving, vy, 0.0)
            twist.vel_command_b[:, 2] = torch.where(moving, wz, 0.0)
            obs = obs.clone() if hasattr(obs, "clone") else obs
            obs_w = obs
            if detector:
                est_err_kick = torch.where(to_kick, (err_ctl[:, :2] - err[:, :2]).norm(dim=1), est_err_kick)
                d_est = (est_w - p).norm(dim=1)
                close = (phase == 0) & seen & ((d_est < 0.45) | (close & (d_est < 0.55)))
                head = close | ((phase == 1) & (t_phase < SETTLE_S / 2))
                obs_w = obs.clone()
                obs_w["actor"][:, HEAD_OBS] = torch.where(head[:, None], torch.tensor(CLOSE_HEAD), 0.0)
            a = torch.where((phase == 2)[:, None], kick(obs), walk(obs_w))
            obs, _, _, _ = env.step(a)
            f = tm.get_term("fell_over")
            fell_phase = torch.where(f & ~fell, phase, fell_phase)
            fell |= f
            t_phase += 1 / 50

    if RECORD:
        states = torch.cat(bank)
        torch.save({"states": states, "fields": mdp.STATE_BANK_FIELDS, "source": f"lineup_exam {walk_ckpt} "
                    f"pass={pass_deg} DONE_POS={DONE_POS} seed={SEED}"}, RECORD)
        print(f"saved {len(states)} handover states to {RECORD} (falls: {int(fell.sum())})")
        return
    b_end = ball.data.root_link_pos_w[:, :2]
    kd = b_end - ball_at_kick
    kdir = wrap(torch.atan2(kd[:, 1], kd[:, 0]) - target)
    ok = ~fell & ~torch.isnan(t_reach)
    kicked = ~fell & (kd.norm(dim=1) > 0.3)  # every robot kicks after its approach (reached or timed out)
    deg = torch.rad2deg
    mode = "DETECTOR" if detector else ("truth + 1 cm noise at handover" if see else "truth")
    print(f"\nline-up + kick exam  walk={walk_ckpt}  kick={kick_ckpt}  aim {aim_deg:+.0f} deg  ({N} robots)  ball: {mode}")
    print(f"reached the kick pose: {(~torch.isnan(t_reach)).float().mean():.0%}  in {t_reach[ok].mean():.1f} s mean "
          f"(tolerance {DONE_POS * 100:.1f} cm / {math.degrees(DONE_YAW):.0f} deg)   falls: {fell.float().mean():.0%}")
    print(f"ball pushed during approach: median {push[~fell].median() * 100:.1f} cm, >5 cm in {(push[~fell] > 0.05).float().mean():.0%}")
    he = hand_err[~fell]
    print(f"placement at kick, ALL robots incl. timeouts (1 s settle): fwd {he[:, 0].abs().mean() * 100:.1f} cm, "
          f"lat {he[:, 1].abs().mean() * 100:.1f} cm, yaw {deg(he[:, 2].abs().mean()):.1f} deg (mean |err|)")
    print(f"kick (all robots): moved the ball in {kicked.float().mean():.0%}; direction vs target "
          f"{deg(kdir[kicked].mean()):+.1f} ± {deg(kdir[kicked].std()):.1f} deg, within 10 deg: "
          f"{(deg(kdir[kicked]).abs() <= 10).float().mean():.0%}, within 20 deg: {(deg(kdir[kicked]).abs() <= 20).float().mean():.0%}")
    r_ok = ~torch.isnan(t_reach)
    if pass_deg is not None:
        good = kicked & (deg(kdir).abs() <= 20)
        print(f"PASS ±{pass_deg:.0f}°: returned within 20° of the passer {good.float().mean():.0%} of robots; "
              f"kick starts {(t_reach[r_ok] + SETTLE_S).mean():.1f} s after the pass (mean, reached), "
              f"ball travel after kick {kd.norm(dim=1)[kicked].median():.2f} m median; ball stopped at {t_stop.nanmean():.1f} s mean")
    print(f"falls by phase (approach/settle/kick): {[int((fell_phase == k).sum()) for k in range(3)]}; "
          f"falls among reached {int((fell & r_ok).sum())}/{int(r_ok.sum())}, timed out {int((fell & ~r_ok).sum())}/{int((~r_ok).sum())}")
    if detector:
        print(f"first sighting: {seen.float().mean():.0%} of robots, after {t_seen.nanmean():.1f} s mean (max {t_seen.nan_to_num(0).max():.1f})")
        e = est_err_kick[~fell & ~est_err_kick.isnan()] * 100
        print(f"estimate error at handover (|est - true| ball offset): mean {e.mean():.1f} cm, p95 {e.quantile(0.95):.1f}, max {e.max():.1f}")
        print(f"rendered {frames} frames (640x360) in {t_render:.0f} s = {t_render / max(frames, 1) * 1000:.1f} ms/frame (render + detect)")
        r = np.array(det_rows, dtype=float)
        print(f"{'true dist m':>12} {'frames':>7} {'centre in frame':>15} {'detected|in':>11} {'det|out':>7} {'|err| mean':>10} {'p95':>5} {'edge':>5} {'close head':>10}  cm")
        for lo, hi in ((0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 2)):
            s = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
            if not len(s):
                continue
            inf, dt = s[:, 1] > 0, s[:, 2] > 0
            ee = s[dt, 3] * 100
            es = f"{ee.mean():10.1f} {np.percentile(ee, 95):5.1f}" if len(ee) else f"{'-':>10} {'-':>5}"
            print(f"{lo:5.2f}-{hi:<6.2f} {len(s):7d} {inf.mean():15.0%} {dt[inf].mean() if inf.any() else math.nan:11.0%} "
                  f"{dt[~inf].sum():7.0f} {es} {s[dt, 4].mean() if dt.any() else math.nan:5.0%} {s[:, 5].mean():10.0%}")


if __name__ == "__main__":
    os.nice(10)
    use_exam_device()
    import torch
    torch.set_num_threads(4)
    import mjlab_microduck.tasks  # noqa: F401
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    walk, kick, *aim = args
    pd = [float(a.split("=")[1]) for a in sys.argv if a.startswith("--pass=")]
    main(walk, kick, float(aim[0]) if aim else 8.0, see="--see" in sys.argv, detector="--detector" in sys.argv,
         pass_deg=pd[0] if pd else None)
