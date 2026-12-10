"""Orange-ball colour detector prototype + sim evaluation on the GC2093 head camera (1280x720, fx 695.6).

  .venv/bin/python scripts/football/ball_detector.py [static|moving|timing|all]     # CPU, niced; default all

Detector (detect + locate): orange HSV threshold → largest 8-connected blob ≥ MIN_AREA → centre direction
(cone fit to the blob's silhouette, see detect) →
ray through the pinhole intrinsics → camera pose → hit the plane z = ball radius → [x, y, visible] in the
robot's yaw frame (same contract as mdp.dribble_ball_obs; visible=0 → x, y are NaN here, the runtime holds
the last-seen value). In sim the camera pose is the simulator's head_camera pose; on the robot it is FK
from the head/leg joint angles + IMU roll/pitch, so encoder backlash and IMU bias add error not modelled here.

  static : walker standing (walk-38250, zero twist) with the head at HOME / LOOK_DOWN (walker-tracked) and at
           the Job 1 dribble pose (kinematic); ball on a grid x 0.08-1.0, y ±0.3.
  moving : dribble4-walk-seed1-c3@1497 dribbling at 0.2 m/s for 20 s; detect on every 50 Hz frame.
  timing : detector ms/frame at 1280x720 and 640x360.
Annotated frames → ../renders/detector/.
"""
import copy
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from camera_view import BALL_R, CAMS, ROOT, pixel_ray, project, setup_camera, standing_states, to_world, to_yaw, yaw_frame  # noqa: E402

OUT = ROOT.parent / "renders" / "detector"
WALK = ROOT / "ckpts/walk-38250/model_38250.pt"
DRIBBLE = ROOT / "ckpts/dribble4-walk-seed1-c3/model_1497.pt"
CAM = "gc2093"
BALL_RGBA = (1.0, 0.4, 0.0, 1.0)  # bright orange (script copy of the model only)
MIN_AREA = 40       # px at 1280x720 (a 1 m ball is ~1800 px); scaled by (w/1280)^2
HUE = (8, 40)       # degrees
SAT_MIN, VAL_MIN = 0.55, 0.25
DRIBBLE_POSE = (0.15, 1.15)  # Job 1 recommended dribble head pose (Δneck, Δhead from HOME)


def orange_mask(img: np.ndarray) -> np.ndarray:
    """HSV threshold, written without the colour conversion: hue in HUE with R max / B min, S, V floors."""
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    span = r - b
    # hue = 60*(g-b)/(r-b) when r >= g >= b; saturation = (r-b)/r; value = r
    return ((r >= g) & (g >= b) & (r >= VAL_MIN * 255) & (span >= SAT_MIN * r)
            & (60 * (g - b) >= HUE[0] * span) & (60 * (g - b) <= HUE[1] * span))


def detect(img: np.ndarray, min_area: float | None = None):
    """Largest orange blob → (u, v, area px, touches frame edge, n boundary px used) or None.

    (u, v) is the pixel of the ball CENTRE's direction, from a cone fit: every silhouette ray of a sphere makes
    the same angle with the camera→centre axis, so with unit boundary rays r_i, solve r_i · w = 1 (least squares,
    then again on the 75% best-fitting points) and axis = w/|w|. Boundary pixels on the frame border are not
    silhouette and are dropped, so a ball cut by the frame edge (or partly hidden by a foot, via the trim) still
    gives its centre. Falls back to the blob centroid with < 12 boundary px. Intrinsics: GC2093, scaled to img."""
    h, w = img.shape[:2]
    mask = orange_mask(img)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return None
    area = np.bincount(lab.ravel())[1:]
    k = int(area.argmax())
    if area[k] < (min_area if min_area is not None else MIN_AREA * (w / 1280) ** 2):
        return None
    sl = ndimage.find_objects(lab)[k]
    blob = lab[sl] == k + 1
    edge = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
    by, bx = np.nonzero(blob & ~ndimage.binary_erosion(blob))
    bx, by = bx + sl[1].start + 0.5, by + sl[0].start + 0.5
    keep = (bx > 1) & (bx < w - 1) & (by > 1) & (by < h - 1)
    bx, by = bx[keep], by[keep]
    if len(bx) < 12:
        ys, xs = np.nonzero(blob)
        return xs.mean() + sl[1].start + 0.5, ys.mean() + sl[0].start + 0.5, int(area[k]), edge, 0
    f = (CAMS[CAM][1] / 2) / math.tan(math.radians(CAMS[CAM][2]) / 2) * w / CAMS[CAM][0]
    rays = np.stack([(bx - w / 2) / f, (by - h / 2) / f, np.ones_like(bx)], 1)  # x right, y down, z forward
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    one = np.ones(len(rays))
    wv = np.linalg.lstsq(rays, one, rcond=None)[0]
    res = np.abs(rays @ wv - 1)
    sel = res <= np.quantile(res, 0.75)
    wv = np.linalg.lstsq(rays[sel], one[sel], rcond=None)[0]
    return w / 2 + f * wv[0] / wv[2], h / 2 + f * wv[1] / wv[2], int(area[k]), edge, int(sel.sum())


def locate(d, c, uv_full, root, floor_z=0.0):
    """Pixel (in 1280x720 coords) → ball centre on the plane z = floor + r → yaw-frame xy."""
    o, dirs = pixel_ray(d, c, CAM, uv_full[0], uv_full[1])
    dv = dirs[0]
    if dv[2] >= -1e-6:
        return None
    p = o + (floor_z + BALL_R - o[2]) / dv[2] * dv
    origin, yaw = yaw_frame(d, root)
    return to_yaw(p[:2], origin, yaw)[0]


def detect_ball(img, d, c, root):
    """Full pipeline → (np.array([x, y, visible]), raw detection)."""
    det = detect(img)
    if det is None:
        return np.array([np.nan, np.nan, 0.0]), None
    s = CAMS[CAM][0] / img.shape[1]
    xy = locate(d, c, (det[0] * s, det[1] * s), root)
    return (np.array([*xy, 1.0]) if xy is not None else np.array([np.nan, np.nan, 0.0])), det


class Cam:
    """Offscreen GC2093 renderer on a private copy of the env model (camera re-aimed, ball orange)."""

    def __init__(self, env_model, scale=1.0, seg=True):
        self.m = copy.deepcopy(env_model)
        self.m.geom_rgba[self.m.geom("ball/ball_geom").id] = BALL_RGBA
        self.c = setup_camera(self.m, CAM)
        self.d = mujoco.MjData(self.m)
        w, h = (round(v * scale) for v in CAMS[CAM][:2])
        self.r = mujoco.Renderer(self.m, h, w)
        self.seg = mujoco.Renderer(self.m, h, w) if seg else None
        if seg:
            self.seg.enable_segmentation_rendering()
        self.root = self.m.jnt_bodyid[0]
        self.ball_body = self.m.body("ball/ball").id
        self.ball_geom = self.m.geom("ball/ball_geom").id
        self.bq = self.m.jnt_qposadr[self.m.joint("ball/ball_free").id]

    def set(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_forward(self.m, self.d)

    def render(self):
        self.r.update_scene(self.d, camera=self.c)
        img = self.r.render()
        if self.seg is None:
            return img, None
        self.seg.update_scene(self.d, camera=self.c)
        s = self.seg.render()
        vis_px = int(np.sum((s[..., 0] == self.ball_geom) & (s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))))
        return img, vis_px

    def truth(self):
        """True ball xy (yaw frame), its projected centre px, and the unoccluded disc area estimate px."""
        origin, yaw = yaw_frame(self.d, self.root)
        b = self.d.xpos[self.ball_body]
        uv, front = project(self.d, self.c, CAM, b[None])
        dist = np.linalg.norm(b - self.d.cam_xpos[self.c])
        f = CAMS[CAM][1] / 2 / math.tan(math.radians(CAMS[CAM][2]) / 2)
        rad = f * BALL_R / math.sqrt(max(dist**2 - BALL_R**2, 1e-9))
        return to_yaw(b[:2], origin, yaw)[0], uv[0] if front[0] else None, math.pi * rad**2


def annotate(img, det, uv_true, lines, path):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    if uv_true is not None:
        u, v = uv_true
        dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(0, 255, 255), width=2)
    if det is not None:
        u, v = det[0], det[1]
        dr.line([u - 14, v, u + 14, v], fill=(255, 0, 255), width=3)
        dr.line([u, v - 14, u, v + 14], fill=(255, 0, 255), width=3)
    for i, t in enumerate(lines):
        dr.text((12, 12 + 18 * i), t, fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def dribble_env():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg
    import mjlab_microduck.tasks  # noqa: F401
    cfg = load_env_cfg("Mjlab-Dribble-Flat-MicroDuck", play=True)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 1e6  # the 20 s episode timed out on moving's last step: reset → travel read ~0.4-0.7 m
    cfg.events.pop("push_robot", None)
    tw = cfg.commands["twist"]  # as skill_exam: a standing-env draw zeroes the twist inside env.step
    tw.resampling_time_range, tw.rel_standing_envs = (1e9, 1e9), 0.0
    cfg.curriculum.pop("standing_envs", None)
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))


def bins_table(rows, key_edges, title):
    """rows: (x_true, gt_in_frame, visible_px, detected, err_m, edge). Prints per-distance detection + error."""
    print(f"\n{title}")
    print(f"{'x range m':>11} {'n':>4} {'in frame':>8} {'detected|vis':>12} {'false+':>6} {'|err| mean':>10} {'p95':>6} {'max':>6} {'edge n':>6} {'clean mean/max':>14}  cm")
    for lo, hi in zip(key_edges, key_edges[1:]):
        r = [t for t in rows if lo <= t[0] < hi]
        if not r:
            continue
        vis = [t for t in r if t[2] >= MIN_AREA]
        det = [t for t in vis if t[3]]
        fp = sum(1 for t in r if t[2] < MIN_AREA and t[3])
        e = np.array([t[4] for t in det]) * 100
        es = f"{e.mean():10.1f} {np.percentile(e, 95):6.1f} {e.max():6.1f}" if len(e) else f"{'-':>10} {'-':>6} {'-':>6}"
        dr = f"{len(det)}/{len(vis)}" if vis else "-"
        ce = np.array([t[4] for t in det if not t[5]]) * 100
        cs = f"{ce.mean():.1f}/{ce.max():.1f}" if len(ce) else "-"
        print(f"{lo:5.2f}-{hi:<5.2f} {len(r):4d} {sum(t[1] for t in r):8d} {dr:>12} {fp:6d} {es} {sum(t[5] for t in det):6d} {cs:>14}")


def static(env):
    cam = Cam(env.unwrapped.sim.mj_model)
    m_vel, states = standing_states(str(WALK), [(0.0, 0.0), (-0.3, 0.6)])
    jn = [cam.m.joint(f"robot/{n}").qposadr[0] for n in ("neck_pitch", "head_pitch")]
    rec = states[0][0].copy()
    rec[jn] = 0.3491 + np.array(DRIBBLE_POSE)
    poses = {"HOME (walker)": states[0][0], "LOOK_DOWN (walker, cmd -0.3/+0.6)": states[1][0],
             f"dribble pose Δ{DRIBBLE_POSE} (kinematic)": rec}
    xs = [0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
    ys = np.round(np.arange(-0.3, 0.301, 0.05), 3)
    for pi, (name, q) in enumerate(poses.items()):
        rows, rows_lo = [], []
        qp = cam.d.qpos.copy()
        qp[: len(q)] = q
        cam.set(qp)
        origin, yaw = yaw_frame(cam.d, cam.root)
        for x in xs:
            for y in ys:
                qp[cam.bq: cam.bq + 3] = [*to_world([x, y], origin, yaw)[0], BALL_R]
                qp[cam.bq + 3: cam.bq + 7] = [1, 0, 0, 0]
                cam.set(qp)
                img, vis_px = cam.render()
                truth, uv_t, _ = cam.truth()
                inf = uv_t is not None and 0 <= uv_t[0] < 1280 and 0 <= uv_t[1] < 720
                for out, im in ((rows, img), (rows_lo, img[::2, ::2])):
                    o, det = detect_ball(im, cam.d, cam.c, cam.root)
                    err = float(np.linalg.norm(o[:2] - truth)) if o[2] else math.nan
                    out.append((x, inf, vis_px, bool(o[2]), err, bool(det and det[3])))
                if (x, y) in ((0.13, 0.0), (0.5, 0.2), (0.2, -0.1)) and vis_px:
                    o, det = detect_ball(img, cam.d, cam.c, cam.root)
                    annotate(img, det, uv_t, [f"{name}", f"true x {truth[0]:.3f} y {truth[1]:.3f}",
                                              f"det  x {o[0]:.3f} y {o[1]:.3f} vis {o[2]:.0f}"],
                             OUT / f"static_pose{pi}_x{x:.2f}_y{y:+.2f}.png")
        edges = [0.07, 0.09, 0.115, 0.145, 0.18, 0.225, 0.275, 0.35, 0.45, 0.55, 0.7, 0.9, 1.1]
        bins_table(rows, edges, f"STATIC 1280x720 — {name}  ({len(ys)} y-positions per x; detected|vis = ball ≥{MIN_AREA} px visible)")
        bins_table(rows_lo, edges, f"STATIC 640x360 — {name}")


def moving(env, seconds=20.0, vx=0.2):
    import torch
    from dataclasses import asdict
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
    task = "Mjlab-Dribble-Flat-MicroDuck"
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device="cpu")
    runner.load(str(DRIBBLE), load_cfg={"actor": True}, strict=True, map_location="cpu")
    pol = runner.get_inference_policy(device="cpu")
    u = env.unwrapped
    cam = Cam(u.sim.mj_model)
    twist, tm = u.command_manager.get_term("twist"), u.termination_manager
    jn = [cam.m.joint(f"robot/{n}").qposadr[0] for n in ("neck_pitch", "head_pitch")]
    u.reset(seed=0)
    obs = env.get_observations()
    rows, worst, resets, heads = [], [], 0, []
    p0 = u.scene["robot"].data.root_link_pos_w[0, :2].clone()
    saved = set()
    with torch.inference_mode():
        for t in range(int(seconds * 50)):
            twist.vel_command_b[:, 0], twist.vel_command_b[:, 1:] = vx, 0.0
            obs, _, done, _ = env.step(pol(obs))
            resets += int(done[0])
            cam.set(u.sim.data.qpos[0].cpu().numpy())
            heads.append(cam.d.qpos[jn] - 0.3491)
            img, vis_px = cam.render()
            truth, uv_t, area_exp = cam.truth()
            o, det = detect_ball(img, cam.d, cam.c, cam.root)
            o_lo, _ = detect_ball(img[::2, ::2], cam.d, cam.c, cam.root)
            err = float(np.linalg.norm(o[:2] - truth)) if o[2] else math.nan
            err_lo = float(np.linalg.norm(o_lo[:2] - truth)) if o_lo[2] else math.nan
            inf = uv_t is not None and 0 <= uv_t[0] < 1280 and 0 <= uv_t[1] < 720
            occl = 1 - vis_px / area_exp if inf else math.nan
            edge = bool(det and det[3])
            rows.append((t / 50, *truth, vis_px, occl, edge, bool(o[2]), err, bool(o_lo[2]), err_lo))
            tag = None
            if o[2] and err > 0.03:
                tag = "bigerr"
            elif vis_px >= MIN_AREA and not o[2]:
                tag = "miss"
            elif t in (100, 500, 900):
                tag = "typical"
            if tag and (tag not in saved or tag == "typical"):
                saved.add(tag)
                worst.append(annotate(img, det, uv_t, [
                    f"t {t / 50:.2f}s  {tag}  visible px {vis_px}  occluded {occl:.0%}  edge {edge}",
                    f"true x {truth[0]:.3f} y {truth[1]:.3f}", f"det  x {o[0]:.3f} y {o[1]:.3f}  err {err * 100:.1f} cm"],
                    OUT / f"moving_t{t:04d}_{tag}.png"))
    a = np.array(rows, dtype=float)
    t, x, y, vis, occl, edge, det, err, det_lo, err_lo = a.T
    hd = np.array(heads)
    print(f"\nMOVING — {DRIBBLE.name} at {vx} m/s for {seconds:.0f} s ({len(a)} frames @50 Hz), env resets: {resets}")
    print(f"robot travelled {float((u.scene['robot'].data.root_link_pos_w[0, :2] - p0).norm()):.2f} m (asked {vx * seconds:.1f} m; a reset restarts the walk)")
    print(f"head delta held (mean ± std): Δneck {hd[:, 0].mean():+.2f}±{hd[:, 0].std():.2f}  Δhead {hd[:, 1].mean():+.2f}±{hd[:, 1].std():.2f}")
    print(f"true ball x {x.mean():.3f}±{x.std():.3f} m (range {x.min():.3f}-{x.max():.3f}), y {y.mean():+.3f}±{y.std():.3f}")
    vm = vis >= MIN_AREA
    print(f"ball visible (≥{MIN_AREA} px) in {vm.mean():.0%} of frames; fully out of frame / hidden {np.mean(vis == 0):.0%}")
    for name, dd, ee in (("1280x720", det, err), ("640x360", det_lo, err_lo)):
        e = ee[dd.astype(bool)] * 100
        print(f"  {name}: detected {dd.mean():.0%} of all frames, {dd[vm].mean():.0%} of visible ones; false+ {int(np.sum(dd.astype(bool) & ~vm))}; "
              f"|err| mean {e.mean():.1f} cm, p50 {np.median(e):.1f}, p95 {np.percentile(e, 95):.1f}, max {e.max():.1f}")
    d_ = det.astype(bool)
    e = err * 100
    for label, sel in (("blob touches frame edge", d_ & (edge > 0)), ("not at edge, occluded >20%", d_ & (edge == 0) & (occl > 0.2)),
                       ("clean (no edge, occl ≤20%)", d_ & (edge == 0) & ~(occl > 0.2))):
        if sel.any():
            print(f"    {label:30}: {sel.sum():4d} frames, |err| mean {e[sel].mean():.1f} cm, p95 {np.percentile(e[sel], 95):.1f}")
    miss = vm & ~d_
    if miss.any():
        print(f"    misses with ball visible: {miss.sum()} frames (visible px median {np.median(vis[miss]):.0f})")
    near = d_ & (x >= 0.10) & (x <= 0.15)
    if near.any():
        print(f"    ball at 10-15 cm ahead: {near.sum()} detections, |err| mean {e[near].mean():.1f} cm, p95 {np.percentile(e[near], 95):.1f}")
    order = np.argsort(-np.nan_to_num(e, nan=-1))[:5]
    print("    worst frames: " + "; ".join(f"t {t[i]:.2f}s err {e[i]:.1f} cm (x {x[i]:.2f}, vis {vis[i]:.0f} px, occl {occl[i]:.0%}, edge {bool(edge[i])})" for i in order))
    print("  saved: " + ", ".join(str(p) for p in worst))


def timing():
    rng = np.random.default_rng(0)
    img = np.full((720, 1280, 3), (70, 110, 95), np.uint8) + rng.integers(0, 20, (720, 1280, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:720, :1280]
    img[(xx - 700) ** 2 + (yy - 500) ** 2 < 60 ** 2] = (255, 110, 10)
    print("\nTIMING (this Mac, one core, numpy+scipy, niced; synthetic frame with one ball)")
    for name, im in (("1280x720", img), ("640x360", np.ascontiguousarray(img[::2, ::2]))):
        detect(im)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            detect(im)
            ts.append(time.perf_counter() - t0)
        print(f"  {name}: {np.median(ts) * 1000:.1f} ms median ({np.min(ts) * 1000:.1f} min)")


if __name__ == "__main__":
    os.nice(10)
    import torch
    torch.set_num_threads(4)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("timing", "all"):
        timing()
    if what in ("static", "moving", "all"):
        env = dribble_env()
        if what in ("static", "all"):
            static(env)
        if what in ("moving", "all"):
            moving(env)
