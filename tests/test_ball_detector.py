"""scripts/football/ball_detector.py + camera_view.py geometry: the re-aimed head camera looks along the head_camera site,
and pixel → ray → ball plane inverts project(); the colour blob finder ignores a small distractor. CPU, no rendering."""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "football"))
import ball_detector as bd  # noqa: E402
import camera_view as cv  # noqa: E402
from mjlab_microduck.robot.microduck_constants import get_standup_spec  # noqa: E402


def _model():
    world = mujoco.MjSpec()
    world.attach(get_standup_spec(), prefix="robot/", frame=world.worldbody.add_frame())
    m = world.compile()
    d = mujoco.MjData(m)
    d.qpos[2] = 0.12
    d.qpos[3:7] = [np.cos(0.2), 0, 0, np.sin(0.2)]  # yawed 23°, so the yaw frame matters
    for n, q in (("neck_pitch", 0.35 - 0.3), ("head_pitch", 0.35 + 0.9)):
        d.qpos[m.joint(f"robot/{n}").qposadr[0]] = q
    return m, d


def test_camera_aims_along_site_and_rays_invert_projection():
    m, d = _model()
    c = cv.setup_camera(m, "gc2093")
    mujoco.mj_forward(m, d)
    axis = -d.cam_xmat[c].reshape(3, 3)[:, 2]
    assert np.allclose(axis, d.site_xmat[m.site("robot/head_camera").id].reshape(3, 3)[:, 0], atol=1e-6)
    assert axis[2] < -0.3  # head pitched down → looking at the floor
    root = m.jnt_bodyid[0]
    origin, yaw = cv.yaw_frame(d, root)
    for xy in ((0.15, 0.0), (0.2, 0.05), (0.12, -0.04)):
        ctr = np.r_[cv.to_world(xy, origin, yaw)[0], cv.BALL_R]
        uv, front = cv.project(d, c, "gc2093", ctr[None])
        assert front[0] and 0 <= uv[0, 0] <= 1280 and 0 <= uv[0, 1] <= 720
        assert np.allclose(bd.locate(d, c, uv[0], root), xy, atol=1e-6)


def test_detect_picks_largest_orange_blob():
    img = np.full((720, 1280, 3), (40, 80, 120), np.uint8)  # blue floor
    yy, xx = np.mgrid[:720, :1280]
    img[(xx - 900) ** 2 + (yy - 300) ** 2 < 50**2] = (255, 110, 10)  # ball
    img[(xx - 100) ** 2 + (yy - 600) ** 2 < 4**2] = (255, 110, 10)  # speck
    img[(xx - 400) ** 2 + (yy - 400) ** 2 < 60**2] = (200, 200, 200)  # grey (not orange)
    u, v, area, edge, _ = bd.detect(img)
    assert abs(u - 900) < 1 and abs(v - 300) < 1 and not edge and 7000 < area < 8500
    assert bd.detect(np.full((360, 640, 3), (40, 80, 120), np.uint8)) is None
    # Exact sphere silhouette (cone of half-angle 5° around the ray to pixel (300, 15)), cut by the top edge:
    # the centroid would sit ~40 px low, the cone fit recovers the centre.
    f = 360 / np.tan(np.radians(cv.CAMS["gc2093"][2]) / 2)
    rays = np.stack([(xx + 0.5 - 640) / f, (yy + 0.5 - 360) / f, np.ones_like(xx, float)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    a = np.array([(300 - 640) / f, (15 - 360) / f, 1.0])
    cut = np.full_like(img, (40, 80, 120))
    cut[rays @ (a / np.linalg.norm(a)) > np.cos(np.radians(5))] = (255, 110, 10)
    u, v, _, edge, _ = bd.detect(cut)
    assert edge and abs(u - 300) < 2 and abs(v - 15) < 2
