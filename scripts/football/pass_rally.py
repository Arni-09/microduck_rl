"""Two robots passing a ball back and forth: walker (receive / line up / walk home) + kick-see, scripted pass logic.

    .venv/bin/python scripts/football/pass_rally.py <walk.pt> <kick_see.pt> [--dist 1.0] [--pairs 16] [--secs 120] [--aim -7]
    uv run mjpython scripts/football/pass_rally.py <walk.pt> <kick_see.pt> --dist 1.5 --view      # watch one pair live

Each pair = TWO mjlab envs, one robot each; the ball is handed between them when it crosses the midline (exact
position, velocity and spin; both envs share the pair's floor friction). Robots stay ~1 m apart and never touch, so
the only thing this misses is robot-robot contact: a pair whose robots come within MIN_GAP is flagged.
Pair frame: robot A's home at the origin facing +x, robot B's home at (dist, 0) facing −x.

Per robot (true ball position, like lineup_exam.py): HOME (ball in the partner's half: walk back to the home spot,
face the partner; a ball rolling toward me: side-step onto its line instead, ≤ INTERCEPT_MAX) → when the ball is in my half: wait facing the partner while it rolls (< 5 cm/s) → LINE UP on the
right-foot kick spot aiming at the partner (+ aim bias; side-step when already behind the ball, orbit otherwise) →
1 s settle → kick-see for 3 s (held ball estimate ±1 cm) → HOME.
Rally ends for a pair at a fall, a ball leaving the lane (|y| > LANE), or no midline crossing for STALL_S.
Reports: passes per pair (midline crossings after a kick), seconds per pass, how rallies ended.
"""
import argparse
import math
import os

import torch

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0
from mjlab_microduck import layout

LANE, STALL_S, MIN_GAP = 1.0, 30.0, 0.5
R_ORBIT, V_MAX, VY_MAX, W_MAX = 0.25, 0.25, 0.1, 0.6
VX_MIN, VY_MIN, WZ_MIN = 0.12, 0.12, 0.3          # walker dead-zone floors; lineup_exam's 0.1/0.08/0.25 deadlocked
                                                    # (vy −0.08 + wz −0.26 asked, robot still for 12 s)
DONE_POS, DONE_YAW, HOME_POS = 0.015, math.radians(5), 0.06
LINEUP_S, SETTLE_S = 8.0, 1.0
KICK_S = float(os.environ.get("KICK_S", 4.5))
UPRIGHT_DEG, KICK_MAX_S = float(os.environ.get("UPRIGHT_DEG", 10)), 8.0  # hand back to the walker only once upright
HANDOVER = []  # (tilt deg, |ang vel| rad/s, ball still at feet) when the kick hands back to the walker
INTERCEPT_MAX = 0.3                                   # m, how far a receiver side-steps onto the ball's line
AIM_MAX = math.radians(15)                            # BallKickAim's trained aim range
HOME, WAIT, LINEUP, SETTLE, KICK, RECOVER = range(6)
STATES = ["home/intercept", "wait", "line-up", "settle", "kick", "recover"]
RECOVER_S, BACKOFF_R = 1.0, 0.2  # after a kick: stand still, then step back if the ball is still at my feet
GATE_POS, GATE_YAW = 0.05, math.radians(20)  # --kick-gate: max ball error / yaw error to start a kick
REGATES = [0]
KSTARTS = []  # per kick start: ball err x, y cm, yaw err deg, line-up timed out
FALLS = []  # (state, s in state, ball distance m, ball speed) per fall


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def walk_cmd(p, yaw, wpt, face):
    """P-controller with the walker's dead-zone floors (lineup_exam.py): drive to wpt, turn to `face`."""
    d = wpt - p
    e_yaw = wrap(face - yaw)
    dbx = torch.cos(yaw) * d[:, 0] + torch.sin(yaw) * d[:, 1]
    dby = -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]
    vx = torch.clamp(1.5 * dbx, -0.1, V_MAX) * torch.clamp(1 - e_yaw.abs() / 1.2, min=0)
    vy = torch.clamp(1.5 * dby, -VY_MAX, VY_MAX)
    wz = torch.clamp(2.0 * e_yaw, -W_MAX, W_MAX)
    vx = torch.where(dbx.abs() > 0.008, torch.sign(vx) * torch.clamp(vx.abs(), min=VX_MIN), 0.0)
    vy = torch.where(dby.abs() > 0.008, torch.sign(vy) * torch.clamp(vy.abs(), min=VY_MIN), 0.0)
    wz = torch.where(e_yaw.abs() > math.radians(3), torch.sign(wz) * torch.clamp(wz.abs(), min=WZ_MIN), 0.0)
    return vx, vy, wz


def main(a):
    from dataclasses import asdict, replace
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_BALL_CFG
    from mjlab_microduck.tasks import mdp
    from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import SEE_NOMINAL, make_microduck_ball_kick_see_env_cfg
    from mjlab_microduck.tasks.microduck_dribble_env_cfg import _rolling_ball_spec

    K, N, D = a.pairs, 2 * a.pairs, a.dist
    sx, sy = SEE_NOMINAL
    cfg = make_microduck_ball_kick_see_env_cfg(play=True)
    cfg.scene.num_envs = N
    cfg.scene.entities["ball"] = replace(MICRODUCK_BALL_CFG, spec_fn=_rolling_ball_spec)
    cfg.episode_length_s = a.secs + 10
    for k in ("push_robot",):
        cfg.events.pop(k, None)
    for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") == "push_robot"]:
        del cfg.curriculum[k]
    cfg.terminations.pop("out_of_terrain_bounds", None)
    global DONE_POS
    DONE_POS = a.done_pos
    global DONE_YAW
    DONE_YAW = math.radians(a.done_yaw)
    if a.aim_input:  # BallKickAim policy: head slot 2 carries the aim angle (kick_aim_obs); 0 while walking
        from mjlab.managers.observation_manager import ObservationTermCfg
        from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import AIM_GAIN, SEE_OBS_SCALE
        cfg.observations["actor"].terms["head_command"] = ObservationTermCfg(
            func=mdp.kick_aim_obs, scale=SEE_OBS_SCALE, params={"aim_gain": AIM_GAIN})
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    walk, kick = [
        (lambda r: (r.load(c, load_cfg={"actor": True}, strict=False, map_location=DEV), r.get_inference_policy(device=DEV))[1])(
            load_runner_cls("Mjlab-BallKick-Flat-MicroDuck")(env, asdict(load_rl_cfg(t)), device=DEV))
        for c, t in ((a.walk, "Mjlab-Velocity-Flat-MicroDuck"), (a.kick, "Mjlab-BallKickSee-Flat-MicroDuck"))]
    getup = None
    if a.getup:  # get-up policy for kicks that end in a stuck kneeling lean
        r = load_runner_cls("Mjlab-BallKick-Flat-MicroDuck")(env, asdict(load_rl_cfg("Mjlab-StandUp-Flat-MicroDuck")), device=DEV)
        r.load(a.getup, load_cfg={"actor": True}, strict=False, map_location=DEV)
        getup = r.get_inference_policy(device=DEV)
    u = env.unwrapped
    robot, ball, tm = u.scene["robot"], u.scene["ball"], u.termination_manager
    print("fell_over:", tm.get_term_cfg("fell_over"))
    twist = u.command_manager.get_term("twist")
    twist.cfg.resampling_time_range = (1e9, 1e9)
    g = torch.Generator().manual_seed(a.seed)  # CPU stream on every EXAM_DEVICE: the same floor frictions on CPU and GPU
    mu = torch.empty(K, device="cpu").uniform_(mdp.PASS_ROLL_MU[0], mdp.PASS_ROLL_MU[-1], generator=g).repeat(2).to(DEV)
    u.sim.model.geom_friction[:, ball.indexing.geom_ids[0], 2] = mu
    viewer = show = writer = None
    if a.view or a.record:  # one combined scene: both robots + the live ball, copied from the two envs every frame
        import time
        import mujoco
        import mujoco.viewer
        from mjlab_microduck.robot.microduck_constants import get_ball_spec, get_standup_spec
        # Same look as mjlab's native viewer (drive.py / play): mjlab's scene.xml visual defaults (headlight, haze)
        # + its checker ground plane (mjlab/terrains/terrain_entity.py), no side panels, shadows off.
        import mjlab
        w = mujoco.MjSpec.from_file(os.path.join(os.path.dirname(mjlab.__file__), "scene", "scene.xml"))
        w.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                      mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3],
                      markrgb=[0.8, 0.8, 0.8], width=300, height=300)
        w.add_material(name="groundplane", textures=["", "groundplane"], texuniform=True, texrepeat=[4, 4],
                       reflectance=0.2)
        w.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], material="groundplane")
        for pre_ in ("a/", "b/"):
            w.worldbody.add_frame().attach_body(get_standup_spec().worldbody.first_body(), pre_, "")
        w.worldbody.add_frame().attach_body(get_ball_spec().worldbody.first_body(), "ball/", "")
        vm = w.compile()
        vd = mujoco.MjData(vm)
        em = u.sim.mj_model
        jn = lambda m, j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        width = {0: 7, 1: 4, 2: 1, 3: 1}  # free, ball, slide, hinge
        def adr_by_suffix(m):  # joint name without its entity prefix → (qpos adr, width), per entity
            out = {}
            for j in range(m.njnt):
                name = jn(m, j)
                ent, _, short = name.rpartition("/")
                out[(ent.split("/")[-1] if ent else "", short)] = (m.jnt_qposadr[j], width[int(m.jnt_type[j])])
            return out
        src, dst = adr_by_suffix(em), adr_by_suffix(vm)
        maps = {}  # viewer entity → list of (env adr, viewer adr, width, is_free)
        for (ent, short), (va, wd) in dst.items():
            key = ("robot" if ent in ("a", "b") else "ball", short)
            if key in src:
                maps.setdefault(ent, []).append((src[key][0], va, wd, wd == 7))
        assert set(maps) == {"a", "b", "ball"} and len(maps["a"]) == len(maps["b"]) == 1 + layout.N_JOINTS, maps.keys()  # free joint + servos
        if a.record:  # offscreen, same camera; one rally of --secs written to an mp4
            import imageio.v2 as imageio
            from render_step_videos import W, H, hud
            rend = mujoco.Renderer(vm, H, W)
            cam = mujoco.MjvCamera()
            writer = imageio.get_writer(a.record, fps=50, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                        quality=None, output_params=["-crf", "27", "-preset", "slow", "-movflags", "+faststart"])
            viewer = type("Rec", (), {"is_running": staticmethod(lambda: True)})()
        else:
            viewer = mujoco.viewer.launch_passive(vm, vd, show_left_ui=False, show_right_ui=False)
            viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            cam = viewer.cam
        cam.lookat[:] = [D / 2, 0, 0.1]
        cam.distance, cam.elevation, cam.azimuth = 1.4 + 0.6 * D, -25, 90
        t_wall = [time.perf_counter()]

        def show(owner_is_a, home, off, now=0.0, n_pass=0):
            qpos = u.sim.data.qpos
            for ent, env_i in (("a", 0), ("b", K)):
                shift = (off[env_i] - home[env_i]).tolist()
                for ea, va, wd, free in maps[ent]:
                    vd.qpos[va:va + wd] = qpos[env_i, ea:ea + wd].cpu().numpy()
                    if free:
                        vd.qpos[va] += shift[0]
                        vd.qpos[va + 1] += shift[1]
            live = 0 if bool(owner_is_a[0]) else K
            shift = (off[live] - home[live]).tolist()
            for ea, va, wd, free in maps["ball"]:
                vd.qpos[va:va + wd] = qpos[live, ea:ea + wd].cpu().numpy()
                if free:
                    vd.qpos[va] += shift[0]
                    vd.qpos[va + 1] += shift[1]
            mujoco.mj_forward(vm, vd)
            if writer is not None:
                rend.update_scene(vd, cam)
                writer.append_data(hud(rend.render(), [f"Pass rally · walker + kick-see, {D:.1f} m apart   t {now:5.1f} s",
                                                       f"passes so far: {n_pass}"], None, None, ""))
                return
            viewer.sync()
            t_wall[0] += 1 / 50  # real time
            time.sleep(max(0.0, t_wall[0] - time.perf_counter()))
    def rally(seed):
        u.reset(seed=seed)

        # Homes: each env's own reset position; A (envs 0..K-1) faces +x, B (K..2K-1) faces −x.
        ids = torch.arange(N)
        home = robot.data.root_link_pos_w[:, :2].clone()
        home_yaw = torch.cat([torch.full((K,), math.radians(a.aim)), torch.full((K,), math.pi)])  # A starts lined up (aim bias)
        pose = robot.data.root_link_pose_w.clone()
        pose[:, 3:7] = torch.stack([torch.cos(home_yaw / 2), torch.zeros(N), torch.zeros(N), torch.sin(home_yaw / 2)], 1)
        robot.write_root_link_pose_to_sim(pose, ids)
        robot.write_root_link_velocity_to_sim(torch.zeros(N, 6), ids)
        # pair frame ↔ env world: pair = w − home + off, off = (0,0) for A, (D,0) for B (B faces −x in both frames)
        off = torch.cat([torch.zeros(K, 2), torch.tensor([[D, 0.0]]).repeat(K, 1)])
        partner = torch.cat([torch.arange(K, N), torch.arange(K)])
        PARK = torch.tensor([0.0, 5.0])  # where a robot's copy of the ball waits while the partner has it (pair frame y)

        def put_ball(env_ids, pos_pair, lin, ang):
            ps = torch.zeros(len(env_ids), 7)
            ps[:, :2] = pos_pair - off[env_ids] + home[env_ids]
            ps[:, 2], ps[:, 3] = 0.035, 1.0
            ball.write_root_link_pose_to_sim(ps, env_ids)
            ball.write_root_link_velocity_to_sim(torch.cat([lin, ang], 1), env_ids)

        # Start: ball resting on A's kick spot (first kick right away), B's copy parked.
        c0, s0 = math.cos(math.radians(a.aim)), math.sin(math.radians(a.aim))
        put_ball(torch.arange(K), torch.tensor([[c0 * sx - s0 * sy, s0 * sx + c0 * sy]]).repeat(K, 1), torch.zeros(K, 3),
                 torch.zeros(K, 3))
        put_ball(torch.arange(K, N), PARK.repeat(K, 1), torch.zeros(K, 3), torch.zeros(K, 3))
        owner_is_a = torch.ones(K, dtype=torch.bool)
        obs = env.get_observations()

        state, t_state = torch.full((N,), HOME), torch.zeros(N)
        kicked = torch.zeros(N, dtype=torch.bool)         # kicked since the ball came to me
        alive = torch.ones(K, dtype=torch.bool)
        end = ["running"] * K
        passes, last_cross = torch.zeros(K, dtype=torch.long), torch.zeros(K)
        min_gap = torch.full((K,), 9.0)
        kicks = torch.zeros(N, dtype=torch.long)
        kick_end = torch.full((N,), -99.0)
        ho_tilt = torch.zeros(N)
        timed_out = torch.zeros(N, dtype=torch.bool)
        kstart = torch.zeros(N, 4)  # at kick start: ball err x, y (cm), yaw err to partner (deg), line-up timed out
        if not hasattr(u, "_kick_ball_est"):
            u._kick_ball_est = torch.zeros(N, 2)
        u._kick_aim = torch.zeros(N)
        aim_held = torch.zeros(N)
        steps = int(a.secs * 50)
        with torch.inference_mode():
            for t in range(steps):
                now = t / 50
                p_w = robot.data.root_link_pos_w[:, :2]
                q = robot.data.root_link_quat_w
                yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                p = p_w - home + off                                    # robot in the pair frame
                b_w = ball.data.root_link_pos_w[:, :2]
                v_w = ball.data.root_link_lin_vel_w
                own = torch.cat([owner_is_a, ~owner_is_a])              # this env holds the live ball
                # live ball in the pair frame, per pair
                idx_live = torch.where(owner_is_a, torch.arange(K), torch.arange(K, N))
                bp = b_w[idx_live] - home[idx_live] + off[idx_live]

                # handover across the midline
                cross = alive & torch.where(owner_is_a, bp[:, 0] > D / 2, bp[:, 0] < D / 2)
                if cross.any():
                    src = idx_live[cross]
                    dst = partner[src]
                    put_ball(dst, bp[cross], v_w[src], ball.data.root_link_ang_vel_w[src])
                    put_ball(src, PARK.repeat(len(src), 1), torch.zeros(len(src), 3), torch.zeros(len(src), 3))
                    kicked_by_src = kicked[src]
                    passes[cross] += kicked_by_src.long()
                    last_cross[cross] = now
                    kicked[src] = False
                    owner_is_a[cross] = ~owner_is_a[cross]
                    own = torch.cat([owner_is_a, ~owner_is_a])

                # end conditions
                ball_spd_live = v_w[idx_live, :2].norm(dim=1)
                gap = (p[:K] - p[K:]).norm(dim=1)
                min_gap = torch.minimum(min_gap, gap)
                f = tm.get_term("fell_over")
                for k in range(K):
                    if not alive[k]:
                        continue
                    if f[k] or f[K + k]:
                        alive[k], end[k] = False, "fall"
                        i = k if f[k] else K + k
                        FALLS.append((STATES[int(state[i])], float(t_state[i]), float((bp[k] - p[i]).norm()),
                                      float(ball_spd_live[k]), now - float(kick_end[i]), float(ho_tilt[i]),
                                      kstart[i].tolist()))
                    elif bp[k, 1].abs() > LANE or bp[k, 0] < -LANE or bp[k, 0] > D + LANE:
                        alive[k], end[k] = False, "ball out of lane"
                    elif now - last_cross[k] > STALL_S:
                        alive[k], end[k] = False, "stall"

                # per-robot state machine, in each env's own world frame
                mine = own                                               # ball is in my half
                pt_w = (p[partner] - off + home)                         # partner position in my world
                aim = torch.atan2(pt_w[:, 1] - p_w[:, 1], pt_w[:, 0] - p_w[:, 0]) + math.radians(a.aim)
                gx, gy = torch.cos(aim), torch.sin(aim)
                new = state.clone()
                ball_spd = v_w[:, :2].norm(dim=1)
                retry = (state == HOME) & mine & (~kicked | (ball_spd < 0.05))  # a weak / missed kick: go again
                kicked &= ~retry
                new = torch.where(retry, WAIT, new)
                new = torch.where((state == WAIT) & (ball_spd < 0.05), LINEUP, new)
                new = torch.where((state == WAIT) & ~mine, HOME, new)
                # line-up target: ball on the kick spot, facing aim
                goal = torch.stack([b_w[:, 0] - (gx * sx - gy * sy), b_w[:, 1] - (gy * sx + gx * sy)], 1)
                rel = p_w - b_w
                xr, yr = rel[:, 0] * gx + rel[:, 1] * gy, -rel[:, 0] * gy + rel[:, 1] * gx
                bl = b_w - p_w
                ex = torch.cos(yaw) * bl[:, 0] + torch.sin(yaw) * bl[:, 1] - sx
                ey = -torch.sin(yaw) * bl[:, 0] + torch.cos(yaw) * bl[:, 1] - sy
                arrived = (torch.stack([ex, ey], 1).norm(dim=1) < DONE_POS) & (wrap(aim - yaw).abs() < DONE_YAW)
                new = torch.where((state == LINEUP) & (arrived | (t_state > LINEUP_S)), SETTLE, new)
                timed_out = torch.where((state == LINEUP) & ~arrived & (t_state > LINEUP_S), True,
                                        torch.where(state == LINEUP, False, timed_out))
                new = torch.where((state == LINEUP) & ~mine, HOME, new)
                to_kick = (state == SETTLE) & (t_state > SETTLE_S)
                if a.kick_gate:  # after a timed-out line-up: kick only if the ball is roughly on the spot, else line up again
                    ok = (torch.stack([ex, ey], 1).norm(dim=1) < GATE_POS) & (wrap(aim - yaw).abs() < GATE_YAW)
                    regate = to_kick & ~ok
                    REGATES[0] += int(regate.sum())
                    new = torch.where(regate, LINEUP, new)
                    to_kick &= ok
                new = torch.where(to_kick, KICK, new)
                u._kick_ball_est = torch.where(to_kick[:, None], torch.stack([ex, ey], 1) + torch.randn(N, 2) * 0.01,
                                               u._kick_ball_est)
                if a.aim_input:  # aim = where the partner is, relative to where I face (clipped to the trained ±15°)
                    aim_held = torch.where(to_kick, wrap(aim - yaw).clamp(-AIM_MAX, AIM_MAX), aim_held)
                tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
                done_kick = (state == KICK) & (((t_state > KICK_S) & (tilt < UPRIGHT_DEG)) | (t_state > KICK_MAX_S))
                kstart = torch.where(to_kick[:, None], torch.stack(
                    [ex * 100, ey * 100, torch.rad2deg(wrap(aim - yaw)), timed_out.float()], 1), kstart)
                if to_kick.any():
                    KSTARTS.extend(kstart[to_kick].tolist())
                kicked |= to_kick  # from the kick's start: the ball crosses the midline ~1 s in, before the kick phase ends
                kicks += to_kick.long()
                new = torch.where(done_kick, RECOVER, new)
                ball_d = (b_w - p_w).norm(dim=1)
                new = torch.where((state == RECOVER) & (t_state > RECOVER_S) & (tilt < UPRIGHT_DEG + 5)
                                  & ((ball_d > BACKOFF_R) | (t_state > 4.0)) | (state == RECOVER) & (t_state > 8.0), HOME, new)
                kick_end = torch.where(done_kick, now, kick_end)
                for i in torch.nonzero(done_kick & torch.cat([alive, alive])).flatten().tolist():
                    g = robot.data.projected_gravity_b[i]
                    ho_tilt[i] = math.degrees(math.acos(min(1.0, -float(g[2]))))
                    HANDOVER.append((math.degrees(math.acos(min(1.0, -float(g[2])))),
                                     float(robot.data.root_link_ang_vel_b[i].norm()), float((b_w[i] - p_w[i]).norm()) < BACKOFF_R,
                                     float(robot.data.root_link_pos_w[i, 2]), float((b_w[i] - p_w[i]).norm()), float(t_state[i])))
                t_state = torch.where(new != state, 0.0, t_state + 1 / 50)
                state = new

                # commands
                behind = ((xr < -0.12) & (yr.abs() < 0.08 + 0.4 * (-xr - 0.12))) | ((xr < -0.03) & (yr.abs() < 0.08))
                phi = torch.atan2(yr, xr)
                side = torch.where(yr >= 0, 1.0, -1.0)
                r_w = torch.clamp(rel.norm(dim=1), min=R_ORBIT)
                orb = torch.stack([b_w[:, 0] + r_w * (gx * torch.cos(phi + 0.6 * side) - gy * torch.sin(phi + 0.6 * side)),
                                   b_w[:, 1] + r_w * (gy * torch.cos(phi + 0.6 * side) + gx * torch.sin(phi + 0.6 * side))], 1)
                wpt = torch.where(behind[:, None], goal, orb)
                near = (goal - p_w).norm(dim=1) < 0.12
                d = wpt - p_w
                face_l = torch.where(near, aim, torch.atan2(d[:, 1], d[:, 0]))
                vx_l, vy_l, wz_l = walk_cmd(p_w, yaw, wpt, face_l)
                face_p = aim - math.radians(a.aim)
                at_home = (p_w - home).norm(dim=1) < HOME_POS
                hold = torch.where(at_home[:, None], p_w, home)
                # intercept: ball rolling toward me → side-step onto its line (perpendicular to the partner direction)
                pair_of = torch.arange(N) % K
                bl_w = bp[pair_of] - off + home                          # live ball in my world
                vl_w = v_w[idx_live[pair_of], :2]
                g0 = torch.stack([torch.cos(face_p), torch.sin(face_p)], 1)
                n0 = torch.stack([-g0[:, 1], g0[:, 0]], 1)
                rb = bl_w - p_w
                s_, l_ = (rb * g0).sum(1), (rb * n0).sum(1)
                vs, vl = (vl_w * g0).sum(1), (vl_w * n0).sum(1)
                coming = (vs < -0.1) & (s_ > 0.1)
                l_hit = (l_ + vl * s_ / (-vs).clamp(min=0.1)).clamp(-INTERCEPT_MAX, INTERCEPT_MAX)
                hold = torch.where(coming[:, None], p_w + n0 * l_hit[:, None], hold)
                vx_h, vy_h, wz_h = walk_cmd(p_w, yaw, hold, face_p)
                vx = torch.where(state == LINEUP, vx_l, torch.where(state == HOME, vx_h, 0.0))
                vy = torch.where(state == LINEUP, vy_l, torch.where(state == HOME, vy_h, 0.0))
                wait = state == WAIT
                vx = torch.where(wait, vx_h, vx)
                vy = torch.where(wait, vy_h, vy)
                wz = torch.where(state == LINEUP, wz_l, torch.where((state == HOME) | wait, wz_h, 0.0))
                vx = torch.where((state == RECOVER) & (t_state > RECOVER_S), -VX_MIN, vx)  # back straight off the ball
                twist.vel_command_b[:, 0], twist.vel_command_b[:, 1], twist.vel_command_b[:, 2] = vx, vy, wz
                u._kick_ball_est = torch.where((state == KICK)[:, None], u._kick_ball_est, 0.0)
                if a.aim_input:
                    u._kick_aim = torch.where(state == KICK, aim_held, 0.0)
                act = torch.where((state == KICK)[:, None], kick(obs), walk(obs))
                if getup is not None:
                    act = torch.where(((state == RECOVER) & (tilt > UPRIGHT_DEG + 5))[:, None], getup(obs), act)
                dead = torch.cat([~alive, ~alive])
                act = torch.where(dead[:, None], walk(obs), act)
                obs, *_ = env.step(act)
                if show is not None:
                    if not viewer.is_running():
                        break
                    show(owner_is_a, home, off, now, int(passes[0]))
                    if not alive.any():
                        print(f"rally over: {end[0]} after {int(passes[0])} passes; restarting")
                        break
                if os.environ.get("RALLY_DEBUG") and t % 100 == 0:
                    print(f"t={now:5.1f} A st{int(state[0])} p({p[0,0]:+.2f},{p[0,1]:+.2f}) yaw{math.degrees(yaw[0]):+4.0f} | "
                          f"B st{int(state[K])} p({p[K,0]:+.2f},{p[K,1]:+.2f}) | ball({bp[0,0]:+.2f},{bp[0,1]:+.2f}) "
                          f"v{ball_spd[idx_live[0]]:.2f} ownA{int(owner_is_a[0])} err({ex[idx_live[0]]:+.3f},{ey[idx_live[0]]:+.3f}) "
                          f"cmd({vx[0]:+.2f},{vy[0]:+.2f},{wz[0]:+.2f})")

        return passes, kicks, end, min_gap

    if a.record:
        with torch.inference_mode():
            passes, *_ = rally(a.seed)
        writer.close()
        print(f"wrote {a.record}: {int(passes[0])} passes")
        return
    if a.view:
        seed = a.seed
        while viewer.is_running():
            with torch.inference_mode():  # env tensors become inference tensors in the first rally
                rally(seed)
            seed += 1
        return
    passes, kicks, end, min_gap = rally(a.seed)
    print(f"\nPASS RALLY  walk={a.walk}  kick={a.kick}  {K} pairs, {D:.1f} m apart, {a.secs:.0f} s, aim {a.aim:+.0f}°, "
          f"line-up ≤{DONE_POS*100:.1f} cm / {math.degrees(DONE_YAW):.0f}°, aim input {'on' if a.aim_input else 'off'}, "
          f"μ_roll {mdp.PASS_ROLL_MU[0]}–{mdp.PASS_ROLL_MU[-1]}")
    for k in range(K):
        print(f"  pair {k:2d}: {int(passes[k]):3d} passes / {int(kicks[k] + kicks[K + k]):2d} kicks, ended: {end[k]:<16} μ {mu[k]:.4f}, closest robots {min_gap[k]:.2f} m"
              + ("  (TOO CLOSE)" if min_gap[k] < MIN_GAP else ""))
    for lab, sel in (("ball sent away", False), ("ball still at feet", True)):
        h = [x for x in HANDOVER if x[2] == sel]
        if h:
            print(f"kick→walk handover, {lab}: {len(h)} kicks, tilt {sum(x[0] for x in h)/len(h):.1f}° mean "
                  f"(max {max(x[0] for x in h):.1f}°), ang vel {sum(x[1] for x in h)/len(h):.2f} rad/s mean")
    for lab, sel in (("upright (<15°)", lambda x: x[0] < 15), ("leaning (>20°)", lambda x: x[0] > 20)):
        h = [x for x in HANDOVER if sel(x)]
        if h:
            print(f"handover {lab}: {len(h)} kicks, trunk z {sum(x[3] for x in h)/len(h):.3f} m mean "
                  f"[{min(x[3] for x in h):.3f}–{max(x[3] for x in h):.3f}], own ball {sum(x[4] for x in h)/len(h):.2f} m away, "
                  f"kick ran {sum(x[5] for x in h)/len(h):.1f} s")
    if FALLS:
        from collections import Counter
        print("falls by state: " + ", ".join(f"{k} {n}" for k, n in Counter(f[0] for f in FALLS).most_common()))
        for st_, ts, bd, bs, ke, ht, ks in FALLS:
            print(f"  fell in {st_:<15} {ts:4.1f} s into it, ball {bd:.2f} m away, ball speed {bs:.2f}, "
                  f"{ke:5.1f} s after my last kick ended, tilt at that handover {ht:4.1f}°"
                  + (f" | kick started with ball err ({ks[0]:+.1f}, {ks[1]:+.1f}) cm, yaw err {ks[2]:+.0f}°"
                     f"{', LINE-UP TIMED OUT' if ks[3] else ''}" if st_ == "kick" else ""))
    if KSTARTS:
        ks = torch.tensor(KSTARTS)
        print(f"kick starts: {len(ks)}; |ball err| mean {ks[:, :2].norm(dim=1).mean():.1f} cm, "
              f"x {ks[:, 0].mean():+.1f}±{ks[:, 0].std():.1f}, y {ks[:, 1].mean():+.1f}±{ks[:, 1].std():.1f} cm; "
              f"|yaw err| mean {ks[:, 2].abs().mean():.0f}° (max {ks[:, 2].abs().max():.0f}°); "
              f"line-up timed out {int(ks[:, 3].sum())}; kicks refused by the gate {REGATES[0]}")
    tot = passes.sum().item()
    print(f"total {tot} passes = {tot / K:.1f} per pair in {a.secs:.0f} s → {a.secs * K / max(tot, 1):.1f} s per pass; "
          f"rallies still running at the end: {sum(e == 'running' for e in end)}/{K}; "
          f"ended by: {', '.join(f'{e} {end.count(e)}' for e in sorted(set(end)) if e != 'running') or '-'}")


if __name__ == "__main__":
    os.nice(10)
    torch.set_num_threads(4)
    use_exam_device()
    ap = argparse.ArgumentParser()
    ap.add_argument("walk")
    ap.add_argument("kick")
    ap.add_argument("--getup", help="get-up policy ckpt, run in recovery while leaning > 15°")
    ap.add_argument("--dist", type=float, default=1.0)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--secs", type=float, default=120.0)
    ap.add_argument("--aim", type=float, default=-7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aim-input", action="store_true",
                    help="BallKickAim kick: feed the partner direction (rel. to my heading, ±15°) into head slot 2")
    ap.add_argument("--kick-gate", action="store_true",
                    help="don't kick when the ball is > 5 cm off the spot or the yaw > 20° off (timed-out line-up): line up again")
    ap.add_argument("--done-pos", type=float, default=DONE_POS, help="line-up position tolerance, m")
    ap.add_argument("--done-yaw", type=float, default=math.degrees(DONE_YAW), help="line-up yaw tolerance, deg")
    ap.add_argument("--record", help="write one pair's rally (--secs) to this mp4 instead (use --pairs 1)")
    ap.add_argument("--view", action="store_true", help="watch one pair live (macOS: run with mjpython); restarts after each rally")
    args = ap.parse_args()
    if args.view:
        args.pairs, args.secs = 1, max(args.secs, 600.0)
    main(args)
