"""What the head camera sees of the floor, from the real head_camera pose in sim (pinhole rays, not trig).

  .venv/bin/python scripts/football/camera_view.py [walk.pt]     # default ckpts/walk-38250/model_38250.pt (CPU, niced)

The walker stands at zero command (3 s) with the head commanded to HOME, then to HEAD_LOOK_DOWN; at each
settled pose the floor footprint and ball visibility are measured for both camera models. Then a
kinematic sweep of neck_pitch/head_pitch (trunk + legs frozen at the HOME stance) finds head poses that
keep a ball from 8 cm to 1 m fully in view on the GC2093.

Camera frame = the head_camera SITE (x optical axis, y image-left, z image-up). The MJCF <camera> of the
same name looks BACKWARD into the head (renders the head's inside), so setup_camera() re-aims it.
"""
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BALL_R = 0.035
# name: (width, height, vertical FOV deg). GC2093: fx 695.6 px @ 1280x720 (Pollen mediad, provisional),
# upright → hFOV 85.2°, vFOV 54.7°. IMX219 (alpha): 62° long axis turned vertical → 9:16 portrait, ~37° wide.
CAMS = {
    "gc2093": (1280, 720, math.degrees(2 * math.atan(360 / 695.6))),
    "imx219": (360, 640, 62.0),
}
HEAD_LOOK_DOWN = (-0.3, 0.6)  # neck_pitch, head_pitch delta from HOME (dribble cfg)


def setup_camera(m: mujoco.MjModel, cam: str) -> int:
    """Re-aim robot/head_camera along the head_camera site, upright, with the camera's FOV. Returns cam id."""
    c, s = m.camera("robot/head_camera").id, m.site("robot/head_camera").id
    assert m.cam_bodyid[c] == m.site_bodyid[s]
    Rs = np.zeros(9)
    mujoco.mju_quat2Mat(Rs, m.site_quat[s])
    Rs = Rs.reshape(3, 3)
    R = np.stack([-Rs[:, 1], Rs[:, 2], -Rs[:, 0]], 1)  # MuJoCo cam: x right, y up, z back
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    m.cam_quat[c], m.cam_pos[c] = q, m.site_pos[s]
    w, h, fovy = CAMS[cam]
    m.cam_fovy[c] = fovy
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    return c


def focal(cam: str) -> float:
    w, h, fovy = CAMS[cam]
    return (h / 2) / math.tan(math.radians(fovy) / 2)


def project(d: mujoco.MjData, c: int, cam: str, pts: np.ndarray):
    """World points (N,3) → pixel (N,2) and in-front mask, through the camera's actual pose."""
    w, h, _ = CAMS[cam]
    R = d.cam_xmat[c].reshape(3, 3)
    p = (pts - d.cam_xpos[c]) @ R  # camera frame
    z = -p[:, 2]
    f = focal(cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([w / 2 + f * p[:, 0] / z, h / 2 - f * p[:, 1] / z], 1)
    return uv, z > 1e-6


def pixel_ray(d: mujoco.MjData, c: int, cam: str, u, v):
    """Pixel coords (continuous, 0..w) → world ray origin, unit directions (N,3)."""
    w, h, _ = CAMS[cam]
    f = focal(cam)
    u, v = np.atleast_1d(u).astype(float), np.atleast_1d(v).astype(float)
    dc = np.stack([(u - w / 2) / f, -(v - h / 2) / f, -np.ones_like(u)], 1)
    dw = dc @ d.cam_xmat[c].reshape(3, 3).T
    return d.cam_xpos[c].copy(), dw / np.linalg.norm(dw, axis=1, keepdims=True)


def yaw_frame(d: mujoco.MjData, root_body: int):
    """(origin xy, yaw) of the robot's yaw frame = trunk root position + heading."""
    q = d.xquat[root_body]
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    return d.xpos[root_body][:2].copy(), yaw


def to_world(xy, origin, yaw):
    xy = np.atleast_2d(xy)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([origin[0] + c * xy[:, 0] - s * xy[:, 1], origin[1] + s * xy[:, 0] + c * xy[:, 1]], 1)


def to_yaw(xy_w, origin, yaw):
    r = np.atleast_2d(xy_w) - origin
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * r[:, 0] + s * r[:, 1], -s * r[:, 0] + c * r[:, 1]], 1)


_SPHERE = None


def ball_in_view(d, c, cam, origin, yaw, x, y, floor_z=0.0, full=True):
    """Ball resting at yaw-frame (x, y): every surface point (full) / the centre inside the image."""
    global _SPHERE
    if _SPHERE is None:  # fibonacci sphere; any silhouette point is the projection of a surface point
        k = np.arange(600) + 0.5
        phi, th = np.arccos(1 - 2 * k / 600), math.pi * (1 + 5 ** 0.5) * k
        _SPHERE = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    ctr = np.r_[to_world([x, y], origin, yaw)[0], floor_z + BALL_R]
    pts = ctr + BALL_R * _SPHERE if full else ctr[None]
    uv, front = project(d, c, cam, pts)
    w, h, _ = CAMS[cam]
    return bool(np.all(front & (uv[:, 0] >= 0) & (uv[:, 0] <= w) & (uv[:, 1] >= 0) & (uv[:, 1] <= h)))


def floor_view(d, c, cam, origin, yaw, floor_z=0.0):
    """Floor footprint: nearest / farthest x ahead (centre column) and half-widths at x = 0.13, 0.30."""
    w, h, _ = CAMS[cam]
    o, dirs = pixel_ray(d, c, cam, [w / 2, w / 2], [h, 0])  # bottom / top edge, centre column
    xs = []
    for dv in dirs:
        t = (floor_z - o[2]) / dv[2] if dv[2] < -1e-9 else math.inf
        xs.append(to_yaw((o + t * dv)[:2], origin, yaw)[0, 0] if math.isfinite(t) else math.inf)
    ys = np.linspace(-1.5, 1.5, 3001)
    half = {}
    for X in (0.13, 0.30):
        pts = np.c_[to_world(np.c_[np.full_like(ys, X), ys], origin, yaw), np.full_like(ys, floor_z)]
        uv, front = project(d, c, cam, pts)
        ok = front & (uv[:, 0] >= 0) & (uv[:, 0] <= w) & (uv[:, 1] >= 0) & (uv[:, 1] <= h)
        half[X] = min(-ys[ok].min(), ys[ok].max()) if ok.any() else 0.0
    return xs[0], xs[1], half


def side_limit(d, c, cam, origin, yaw, x, full=True):
    """Largest |y| (1 mm steps, the worse side) at which a ball at x stays in view."""
    lim = []
    for sgn in (1, -1):
        y = 0.0
        if not ball_in_view(d, c, cam, origin, yaw, x, 0.0, full=full):
            return 0.0
        while y < 1.5 and ball_in_view(d, c, cam, origin, yaw, x, sgn * (y + 0.001), full=full):
            y += 0.001
        lim.append(y)
    return min(lim)


def ball_x_range(d, c, cam, origin, yaw, full=True):
    """Nearest / farthest centre-line x (5 mm steps, 0 → 3 m) with the ball fully (or its centre) in view."""
    xs = [x for x in np.arange(0.0, 3.0, 0.005) if ball_in_view(d, c, cam, origin, yaw, x, 0.0, full=full)]
    return (round(float(xs[0]), 3), round(float(xs[-1]), 3)) if xs else (math.nan, math.nan)


def standing_states(walk_ckpt: str, head_deltas):
    """Walker at zero twist, head commanded to each delta for 3 s → [(robot qpos, achieved neck/head delta)]."""
    import torch
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    import mjlab_microduck.tasks  # noqa: F401

    task = "Mjlab-Velocity-Flat-MicroDuck"
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    cfg.events.pop("push_robot", None)
    for k in ("twist", "head_pose", "body_pose"):
        cfg.commands[k].resampling_time_range = (1e9, 1e9)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device="cpu")
    runner.load(walk_ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
    pol = runner.get_inference_policy(device="cpu")
    u = env.unwrapped
    cm = u.command_manager
    m = u.sim.mj_model
    jn = [m.joint(f"robot/{n}").qposadr[0] for n in ("neck_pitch", "head_pitch")]
    home = np.array([0.3491, 0.3491])  # HOME_FRAME neck/head pitch (both 20°)
    u.reset(seed=0)
    out = []
    with torch.inference_mode():
        obs = env.get_observations()
        for hd in head_deltas:
            for t in range(150):
                cm.get_term("twist").vel_command_b[:] = 0.0
                cm.get_term("body_pose").command[:] = 0.0
                hc = cm.get_term("head_pose").command
                hc[:] = 0.0
                hc[:, 0], hc[:, 1] = hd
                obs, _, _, _ = env.step(pol(obs))
            q = u.sim.data.qpos[0].cpu().numpy().copy()
            out.append((q, q[jn] - home))
    return m, out


def main(walk_ckpt):
    m, states = standing_states(walk_ckpt, [(0.0, 0.0), HEAD_LOOK_DOWN])
    d = mujoco.MjData(m)
    root = m.jnt_bodyid[0]  # trunk (free joint) = root_link of the policy's yaw frame
    jn = [m.joint(f"robot/{n}").qposadr[0] for n in ("neck_pitch", "head_pitch")]
    home = np.array([0.3491, 0.3491])

    def pose(q):
        d.qpos[: len(q)] = q
        mujoco.mj_forward(m, d)
        return yaw_frame(d, root)

    print(f"\nstanding pose from {walk_ckpt} (zero twist, 3 s per head command); floor z = 0\n")
    hdr = (f"{'camera':7} {'head (cmd → achieved Δneck/Δhead)':36} {'cam z':>6} {'axis pitch':>10} {'near':>6} {'far':>6}"
           f" {'½w@13':>6} {'½w@30':>6} {'ball@13 full':>12} {'|y| max full/ctr':>17} {'ball x0..x1':>13}")
    print(hdr)
    for name, (q, ach) in zip(("HOME", "LOOK_DOWN"), states):
        for cam in CAMS:
            c = setup_camera(m, cam)
            origin, yaw = pose(q)
            near, far, half = floor_view(d, c, cam, origin, yaw)
            axis = -d.cam_xmat[c].reshape(3, 3)[:, 2]
            pitch = math.degrees(math.asin(-axis[2]))  # + = looking down
            full = ball_in_view(d, c, cam, origin, yaw, 0.13, 0.0)
            print(f"{cam:7} {name:9} → {ach[0]:+.2f}/{ach[1]:+.2f}{'':15} {d.cam_xpos[c][2]:6.3f} {pitch:9.1f}° "
                  f"{near:6.3f} {far:6.2f} {half[0.13]:6.3f} {half[0.30]:6.3f} {'yes' if full else 'NO':>12} "
                  f"{side_limit(d, c, cam, origin, yaw, 0.13):8.3f}/{side_limit(d, c, cam, origin, yaw, 0.13, full=False):.3f}  {ball_x_range(d, c, cam, origin, yaw)}")
    print("(near/far: floor x ahead of the trunk root along the centre column; ½w: floor half-width; m)")

    # Kinematic head sweep on the GC2093, trunk/legs frozen at the HOME stance.
    cam = "gc2093"
    c = setup_camera(m, cam)
    q0 = states[0][0].copy()
    lim = m.jnt_range[[m.joint("robot/neck_pitch").id, m.joint("robot/head_pitch").id]]
    rows = []
    for dn in np.arange(-0.8, 0.41, 0.05):
        for dh in np.arange(-0.4, 1.21, 0.05):
            q = q0.copy()
            q[jn] = home + [dn, dh]
            if np.any(q[jn] < lim[:, 0]) or np.any(q[jn] > lim[:, 1]):
                continue
            origin, yaw = pose(q)
            x0, x1 = ball_x_range(d, c, cam, origin, yaw)
            c0, c1 = ball_x_range(d, c, cam, origin, yaw, full=False)
            if x0 < x1:
                near, far, half = floor_view(d, c, cam, origin, yaw)
                ok13 = ball_in_view(d, c, cam, origin, yaw, 0.13, 0.0)
                rows.append((dn, dh, x0, x1, near, far, half[0.13], side_limit(d, c, cam, origin, yaw, 0.13) if ok13 else 0.0, c0, c1))
    print("\nGC2093 kinematic head sweep (HOME stance). Ball fully in view on the centre line from x0 to x1:")
    hit = [r for r in rows if r[2] <= 0.08 and r[3] >= 1.0]
    print(f"  poses with 0.08 → 1.0 m: {len(hit)}")
    print(f"{'need x0 <=':>10} {'Δneck':>6} {'Δhead':>6} {'x0':>6} {'x1':>6} {'floor near':>10} {'far':>6} {'½w@13':>6} {'|y|max@13':>9}")
    for need in (0.08, 0.10, 0.12, 0.13, 0.15):
        cand = [r for r in rows if r[2] <= need]
        if cand:
            r = max(cand, key=lambda r: (round(r[3], 2), -abs(r[0])))  # farthest reach; prefer less neck
            print(f"{need:10.2f} {r[0]:+6.2f} {r[1]:+6.2f} {r[2]:6.3f} {r[3]:6.2f} {r[4]:10.3f} {r[5]:6.2f} {r[6]:6.3f} {r[7]:9.3f}   centre in view {r[8]:.3f}..{r[9]:.2f}")
    print("  centre-only (ball partly cut by the frame edge but detectable):")
    for need in (0.08, 0.10, 0.13):
        r = max([r for r in rows if r[8] <= need], key=lambda r: round(r[9], 2))
        print(f"    centre x0 <= {need:.2f}: Δneck {r[0]:+.2f} Δhead {r[1]:+.2f}  centre {r[8]:.3f}..{r[9]:.2f}  full {r[2]:.3f}..{r[3]:.2f}")
    for dn, dh in ((-0.3, 0.6), (-0.51, 0.71), (0.15, 1.15)):  # LOOK_DOWN target, dribble4@1497 holds, recommended
        q = q0.copy()
        q[jn] = home + [dn, dh]
        origin, yaw = pose(q)
        print(f"  Δneck {dn:+.2f} Δhead {dh:+.2f}: ball full {ball_x_range(d, c, cam, origin, yaw)} centre {ball_x_range(d, c, cam, origin, yaw, False)}  cam z {d.cam_xpos[c][2]:.3f}"
              f"  cam x ahead {to_yaw(d.cam_xpos[c][:2], origin, yaw)[0, 0]:+.3f}")


if __name__ == "__main__":
    os.nice(10)
    import torch
    torch.set_num_threads(4)
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "ckpts/walk-38250/model_38250.pt"))
