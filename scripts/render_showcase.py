"""Render showcase mp4s: one robot, tracking camera, no random shoves.

  uv run scripts/render_showcase.py [name ...]      # default: all clips -> ../showcase/
"""
import sys
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import torch
from tensordict import TensorDict

import mjlab_microduck.tasks  # noqa: F401
from ckpt import fetch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

OUT = Path(__file__).resolve().parents[2] / "showcase"
SECONDS = 15

# name: (task, (run, iteration) -> ckpts/<run>/model_<N>.pt, lin_vel_x range or None = task default,
#        camera distance m[, azimuth deg])
CLIPS = {
    "1_walk_38250": ("Mjlab-Velocity-Flat-MicroDuck", ("walk-38250", 38250), (0.25, 0.4), 0.9),
    "2_dribble_legs_10k": ("Mjlab-Dribble-Flat-MicroDuck", ("dribble-legs-seed1", 9999), None, 1.0, 45.0),
    "3_skates_walking_10k": ("Mjlab-Velocity-Flat-MicroDuck-Rollers", ("skate-seed1", 9999), (0.6, 0.6), 0.9),
    "4_skates_swizzle_6k": ("Mjlab-Velocity-Swizzle-MicroDuck", ("swizzle-seed1", 5999), (0.6, 0.6), 0.9),
    "5_skates_swizzle_12k": ("Mjlab-Velocity-Swizzle-MicroDuck", ("swizzle-seed1-c2", 11998), (0.6, 0.6), 0.9),
}


def render(name: str) -> Path:
    task, (run, it), vx, dist, *az = CLIPS[name]
    ckpt = str(fetch(run, it))
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    cfg.events.pop("push_robot", None)
    if vx is not None:
        cfg.commands["twist"].ranges.lin_vel_x = vx
        cfg.curriculum.pop("standing_envs", None)  # no "stand still" commands
        cfg.commands["twist"].rel_standing_envs = 0.0
    # The checkpoint restores the step counter, so curricula jump to their final stage and the
    # head-pose command samples random look-targets over the full range. Look straight ahead.
    if "head_pose_range" in cfg.curriculum:
        cfg.curriculum.pop("head_pose_range")
        cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
    # Command arrow just above the robot (default sits ~40 cm up, out of frame).
    cfg.commands["twist"].viz.scale, cfg.commands["twist"].viz.z_offset = 0.5, 0.2  # = 0.2 m up
    cfg.viewer.width, cfg.viewer.height = 1280, 720
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = dist, -25.0, (az or [135.0])[0]
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode="rgb_array"))
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device="cpu")
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    u = env.unwrapped
    obs = TensorDict(u.reset(seed=0)[0], batch_size=[1])
    fps = round(1 / u.step_dt)
    path = OUT / f"{name}.mp4"
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8) as w, torch.inference_mode():
        for _ in range(SECONDS * fps):
            obs, *_ = env.step(policy(obs))
            w.append_data(u.render())
    env.close()
    return path


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for n in sys.argv[1:] or CLIPS:
        print("wrote", render(n), flush=True)
