"""Drive a skating policy yourself: arrow keys instead of random commands.

  uv run mjpython scripts/football/drive.py ckpts/<run>/model_<N>.pt TASK   # TASK must match the run (wrong task = it falls)
  (get one first: uv run scripts/football/ckpt.py <run> [N])

  UP / DOWN     throttle ±0.1   (0 = coast, + = push, - = brake / go backwards)
  LEFT / RIGHT  turn the target heading 15° per press (blue arrow = where it should go);
                on tasks without a heading (walk, dribble): turn rate ±0.2 rad/s per press
  Episodes don't time out here; a fall or a lost ball (> 0.5 m) still resets.
  Enter = reset, Space = pause (viewer defaults; RIGHT also steps one extra frame, harmless)

No random commands, no shoves, head looks straight ahead. Starts at throttle 0.
"""
import math
import sys
from dataclasses import asdict

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.native.keys import KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_UP

ckpt = sys.argv[1]
if len(sys.argv) < 3:
    sys.exit(__doc__)
TASK = sys.argv[2]

cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = 1
cfg.events.pop("push_robot", None)
for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") == "push_robot"]:
    del cfg.curriculum[k]  # its schedule would look the removed event up and crash (kick tasks)
cfg.terminations.pop("time_out", None)  # drive as long as you like (falls / ball lost still reset)
cfg.commands["twist"].resampling_time_range = (1e9, 1e9)  # never pick a random command
cfg.commands["twist"].rel_standing_envs = 0.0  # else 10% of resets pin the speed at 0
cfg.curriculum.pop("speed_range", None)  # restarts at stage 0 on load -> range shrank to 0-0.3
lo, hi = cfg.commands["twist"].ranges.lin_vel_x
wlo, whi = cfg.commands["twist"].ranges.ang_vel_z  # turn-rate limits for tasks without a heading target
if "head_pose" in cfg.commands:  # checkpoint restores the step counter -> full-range head targets
    cfg.curriculum.pop("head_pose_range", None)
    cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
cfg.commands["twist"].viz.scale, cfg.commands["twist"].viz.z_offset = 0.5, 0.2

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
twist = env.unwrapped.command_manager.get_term("twist")
want = {"throttle": 0.0, "turn": 0}


HEADING_STEP_DEG = 15


def on_key(key: int) -> None:  # viewer thread: only touch `want`
    if key == KEY_UP:
        want["throttle"] = round(min(hi, want["throttle"] + 0.1), 2)
    elif key == KEY_DOWN:
        want["throttle"] = round(max(lo, want["throttle"] - 0.1), 2)
    elif key == KEY_LEFT:
        want["turn"] += 1
    elif key == KEY_RIGHT:
        want["turn"] -= 1
    else:
        return
    if hasattr(twist, "_target_heading_w"):
        print(f"throttle {want['throttle']:+.1f}   heading {want['turn'] * HEADING_STEP_DEG:+d}° (world)", flush=True)
    else:
        print(f"throttle {want['throttle']:+.1f}   turn rate {min(whi, max(wlo, want['turn'] * 0.2)):+.1f} rad/s", flush=True)


def drive(obs):  # main thread: write the command, then act (one step of lag, 20 ms)
    twist.vel_command_b[:, 0] = want["throttle"]
    twist.vel_command_b[:, 1] = 0.0  # no sideways drift
    if hasattr(twist, "_speed"):  # DribbleDir: throttle = ball speed, heading = where the ball should go
        twist._speed[:] = max(0.0, want["throttle"])
        twist.is_standing_env[:] = False
    if hasattr(twist, "_target_heading_w"):
        twist._target_heading_w[:] = math.radians(want["turn"] * HEADING_STEP_DEG)
    else:  # no heading target (walk, dribble): each LEFT/RIGHT press = 0.2 rad/s of turning
        twist.vel_command_b[:, 2] = min(whi, max(wlo, want["turn"] * 0.2))
    return policy(obs)


print(__doc__)
NativeMujocoViewer(env, drive, key_callback=on_key).run()
