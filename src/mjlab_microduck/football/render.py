"""Offscreen rendering of a FootballPhysics match (MUJOCO_GL=egl for headless)."""

from __future__ import annotations

import numpy as np
import mujoco

from mjlab_microduck.football import field as F


class MatchRenderer:
    def __init__(self, phys, width=960, height=540, view="broadcast"):
        self.phys = phys
        self.r = mujoco.Renderer(phys.model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.set_view(view)
        self.opt = mujoco.MjvOption()

    def set_view(self, view):
        if view == "top":
            self.cam.lookat[:] = [0, 0, 0]
            self.cam.distance = 3.6
            self.cam.azimuth = 90
            self.cam.elevation = -89
        else:   # broadcast: from the side, high
            self.cam.lookat[:] = [0, 0, 0]
            self.cam.distance = 3.4
            self.cam.azimuth = 90
            self.cam.elevation = -50

    def frame(self, follow_ball=False, text=None):
        if follow_ball:
            b = self.phys.data.qpos[self.phys.ball_q:self.phys.ball_q + 2]
            self.cam.lookat[:2] = 0.5 * b
        self.r.update_scene(self.phys.data, camera=self.cam, scene_option=self.opt)
        img = self.r.render().copy()
        if text:
            img = _overlay_text(img, text)
        return img


def _overlay_text(img, text):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return img
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 22], fill=(0, 0, 0))
    d.text((5, 5), text, fill=(255, 255, 255))
    return np.asarray(im)


def save_video(frames, path, fps=25):
    import imageio.v3 as iio
    iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264", quality=7)


def save_image(img, path):
    import imageio.v3 as iio
    iio.imwrite(path, img)
