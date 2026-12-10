"""Render one showcase mp4 per training step: scripted commands + a HUD of asked vs actual motion.

  uv run scripts/football/render_step_videos.py [step-id ...]     # default: every clip in CLIPS

Writes OUT/<step-id>.mp4 (H.264, yuv420p, faststart, 960x540, 50 fps). One robot, no shoves,
tracking camera that slowly follows the robot's heading (3/4 front view).
Both arrows are world-frame and start at the robot. Yellow = actual velocity (0.5 s average).
Blue = asked velocity, rotated by the asked heading: start heading + integrated turn command
(or the target heading on heading tasks), so an ignored turn makes blue swing away from yellow.
Commands never jump: each step they slew toward the segment's values (RAMP rates), so speed and turn
ease in and out. Add a clip = add one CLIPS line. Segment = (seconds, label, forward, turn):
  forward: m/s, or push throttle on THROTTLE_TASKS;
  turn:    rad/s (+ = left) on tasks without a heading target (walk, dribble),
           target heading in degrees from the start heading (+ = left) on heading tasks
           (Swizzle*), ignored where the task disables heading (Rollers, Stride2).
The 20 s training time-out is lifted for rendering (the policy sees no clock).
Episodic clips (EPISODIC: kick, get-up) are a list of attempts instead, (seconds, label, reset params):
each attempt resets the env itself (episode time-out lifted), overriding the named reset event's params
so every ball spot / fall pose is chosen, not drawn (torch is seeded per attempt). The policy is then
held off for HOLD_S so the "before" is visible: "joints" keeps physics running with the joints held where
the reset left them (the fallen robot settles on the floor), "pause" shows the reset state still (an
unpowered stand tips over within ~1 s). The rest of the attempt shows the action and lets it settle.
"""
import math
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / "renders"  # then copied into folio src/private/microduck/videos/
W, H = 960, 540
THROTTLE_TASKS = {"Mjlab-Velocity-Flat-MicroDuck-Rollers", "Mjlab-Velocity-Swizzle-MicroDuck"}
BAR_MAX = 0.8  # m/s, right end of the speed bar
RAMP = {"fwd": 0.15, "turn": 0.2, "heading": 15.0}  # slew per second: m/s (or throttle), rad/s, degrees
HOLD_S = 1.5  # episodic clips: policy off after each reset
KICK_SPOT = (0.105, -0.042)  # BallKickSee nominal ball centre in the robot's yaw frame (+y = left)
FACE_DOWN = {"face_down_prob": 1.0, "face_up_prob": 0.0, "sitting_prob": 0.0, "standing_prob": 0.0}  # get-up start poses
FACE_UP = {**FACE_DOWN, "face_down_prob": 0.0, "face_up_prob": 1.0}
# episodic step id: (reset event whose params each attempt overrides, params set for every attempt, hold kind)
EPISODIC = {"legs-5-kick": ("reset_ball", {"noise_xy": 0.0}, "pause"),
            "legs-6-getup": ("set_ground_state", {**FACE_DOWN, "face_up_roll_max": 0.0}, "joints")}

DRIBBLE = [(2, "stand", 0, 0), (8, "forward 0.2", 0.2, 0), (10, "forward 0.3", 0.3, 0),
           (7, "forward 0.2", 0.2, 0), (3, "stop", 0, 0)]
DRIBBLE_TURN = [(2, "stand", 0, 0), (5, "forward 0.2", 0.2, 0), (18, "forward 0.2 + turn left 0.4", 0.2, 0.4),
                (3, "forward 0.2", 0.2, 0), (2, "stop", 0, 0)]
BALL_CAM = (1.0, 140.0)
# DribbleDir: turn = world direction the BALL should go, degrees from the start heading; it jumps (held goal, as trained)
DRIBBLE_DIR = [(2, "stand", 0, 0), (6, "ball goal: straight ahead", 0.2, 0), (9, "ball goal: 90° left", 0.2, 90),
               (11, "ball goal: 180° round (90° right of start)", 0.2, -90), (4, "stop", 0, -90)]
GLIDE = [(2, "stand", 0, 0), (6, "throttle 0.5, straight", 0.5, 0), (7, "throttle 0.5, heading +45° (left)", 0.5, 45),
         (7, "throttle 0.5, heading +90° (left)", 0.5, 90), (8, "throttle 0.5, heading +135° (left)", 0.5, 135)]

# step id: (title, task, checkpoint under ckpts/, segments[, (camera distance m, azimuth deg from the robot's heading)])
# Every clip is 30 s; turning clips turn one way only, so heading drift accumulates visibly.
CLIPS = {
    "legs-1-walk": ("Legs 1 · Walk", "Mjlab-Velocity-Flat-MicroDuck", "walk-38250/model_38250.pt", [
        (2, "stand", 0, 0), (4, "forward 0.2", 0.2, 0), (12, "forward 0.3 + turn left 0.5", 0.3, 0.5),
        (4, "forward 0.3", 0.3, 0), (4, "turn left on the spot", 0, 0.8), (4, "stop", 0, 0)]),
    "legs-2-dribble": ("Legs 2 · Dribble", "Mjlab-Dribble-Flat-MicroDuck", "dribble-legs-seed1/model_9999.pt",
                       DRIBBLE, (1.0, 140.0)),
    "legs-3-dribble2": ("Legs 3 · Dribble v2", "Mjlab-Dribble2-Flat-MicroDuck", "dribble2-seed1/model_2999.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3b-dribble3": ("Legs 3b · Dribble v3", "Mjlab-Dribble3-Flat-MicroDuck", "dribble3-seed1/model_2999.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3c-dribble4": ("Legs 3c · Turn-gate", "Mjlab-Dribble4-Flat-MicroDuck", "dribble4-walk-seed1-c3/model_1497.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3d-dribble5": ("Legs 3d · Dribble v5", "Mjlab-Dribble5-Flat-MicroDuck", "dribble5-seed1/model_499.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3e-dribble6": ("Legs 3e · Dribble v6", "Mjlab-Dribble6-Flat-MicroDuck", "dribble6-seed1/model_499.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3f-dribble7": ("Legs 3f · Dribble v7", "Mjlab-Dribble7-Flat-MicroDuck", "dribble7-seed1/model_499.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3g-turn-tightgate": ("Legs 3g · Tight gate", "Mjlab-DribbleTurnTightGate-Flat-MicroDuck",
                               "dribble-turn-tightgate-from-turngate1497-s1/model_499.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3h-dribble-head": ("Legs 3h · Free head", "Mjlab-DribbleHead-Flat-MicroDuck",
                             "dribble-head-from-turngate1497-s1-c2/model_750.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3i-dribble-truth": ("Legs 3i · True ball position", "Mjlab-DribbleTruth-Flat-MicroDuck",
                              "dribble-truth-walk-s1-c2/model_998.pt", DRIBBLE_TURN, BALL_CAM),
    "legs-3j-dribble-dir": ("Legs 3j · Dribble to a direction", "Mjlab-DribbleDir-Flat-MicroDuck",
                            "dribble-dir-from-head750-s1/model_499.pt", DRIBBLE_DIR, BALL_CAM),
    # PLAIN: the task's own commands and resets (ball rolled in by the virtual passer each 8 s episode)
    "legs-7-pass-rl": ("Legs 7 · Pass, trained (150 it)", "Mjlab-Pass-Flat-MicroDuck",
                       "pass-from-walk38250-s1/model_149.pt", 32, BALL_CAM),
    "legs-5-kick": ("Legs 5 · Kick-see (500 it)", "Mjlab-BallKickSee-Flat-MicroDuck", "kick-see-from-pollenkick2000-s1/model_499.pt",
                    [(4.5, "ball on its spot", {"offset": KICK_SPOT}),
                     (4.5, "ball 3 cm left of its spot", {"offset": (KICK_SPOT[0], KICK_SPOT[1] + 0.03)}),
                     (4.5, "ball 2 cm right of its spot", {"offset": (KICK_SPOT[0], KICK_SPOT[1] - 0.02)})],
                    (0.9, 140.0)),
    "legs-6-getup": ("Legs 6 · Get up (Pollen)", "Mjlab-StandUp-Flat-MicroDuck", "pollen-stand/model_9750.pt",
                     [(5, "lying face down", FACE_DOWN), (5, "lying on its back", FACE_UP), (5, "lying face down", FACE_DOWN)], (1.0, 120.0)),
    "skates-1-stride": ("Skates 1 · Stride", "Mjlab-Velocity-Flat-MicroDuck-Rollers", "skate-seed1/model_9999.pt", [
        (3, "stand", 0, 0), (12, "throttle 0.3", 0.3, 0), (15, "throttle 0.6", 0.6, 0)]),
    "skates-2-glide": ("Skates 2 · Glide", "Mjlab-Velocity-Swizzle-MicroDuck", "swizzle-seed1/model_5999.pt", GLIDE),
    "skates-3-glide-c2": ("Skates 3 · Glide (more training)", "Mjlab-Velocity-Swizzle-MicroDuck",
                          "swizzle-seed1-c2/model_11998.pt", GLIDE),
    "skates-4-speed": ("Skates 4 · Speed", "Mjlab-Velocity-SwizzleSpeed-MicroDuck", "swizzlespeed-seed1/model_1750.pt", [
        (2, "stand", 0, 0), (4, "0.2 m/s", 0.2, 0), (4, "0.4 m/s", 0.4, 0), (5, "0.5 m/s", 0.5, 0),
        (7, "0.5 m/s, heading +90° (left)", 0.5, 90), (8, "0.5 m/s, heading +180° (left)", 0.5, 180)]),
    "skates-5-stride2": ("Skates 5 · Stride 2", "Mjlab-Velocity-Stride2-MicroDuck", "stride2-seed1/model_5999.pt", [
        (2, "stand", 0, 0), (8, "0.2 m/s", 0.2, 0), (10, "0.4 m/s", 0.4, 0), (10, "0.6 m/s", 0.6, 0)]),
    "skates-6-speed2": ("Skates 6 · Speed 2", "Mjlab-Velocity-SwizzleSpeed2-MicroDuck",
                        "swizzlespeed2-seed1/model_2499.pt", [
        (2, "stand", 0, 0), (5, "0.1 m/s", 0.1, 0), (6, "0.3 m/s", 0.3, 0), (6, "0.3 m/s, heading +30° (left)", 0.3, 30),
        (6, "0.6 m/s, heading +60° (left)", 0.6, 60), (5, "0.6 m/s, heading +90° (left)", 0.6, 90)]),
}


def font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size)
    except OSError:
        return ImageFont.load_default(size=size)


F_BIG, F = font(22), font(18)


def yaw_of(q: torch.Tensor) -> float:
    w, x, y, z = q.tolist()
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading_of(q: torch.Tensor) -> float:
    """Facing direction that stays defined lying down: body x, or body z (the spine) when x points at floor/sky."""
    w, x, y, z = q.tolist()
    ex = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    ez = (2 * (x * z + w * y), 2 * (y * z - w * x))
    return math.atan2(ex[1] - ex[2] * ez[1], ex[0] - ex[2] * ez[0])


def hud(frame: np.ndarray, lines: list[str], asked: float | None, actual: float | None, legend: str) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    over = Image.new("RGBA", img.size)
    d = ImageDraw.Draw(over)
    wbox = max(430, 32 + max(d.textlength(s, font=F_BIG if i == 0 else F) for i, s in enumerate(lines)))
    d.rounded_rectangle((8, 8, wbox, 22 + 26 * len(lines) + (30 if actual is not None else 4)), 10, fill=(0, 0, 0, 120))
    for i, s in enumerate(lines):
        d.text((20, 16 + 26 * i), s, font=F_BIG if i == 0 else F, fill=(255, 255, 255, 255))
    # speed bar: yellow fill = actual, white tick = asked
    x0, x1, y = 20, 418, 22 + 26 * len(lines)
    if actual is None:  # no speed bar
        return np.asarray(Image.alpha_composite(img, over).convert("RGB"))
    d.rectangle((x0, y, x1, y + 14), outline=(200, 200, 200, 255))
    d.rectangle((x0, y, x0 + (x1 - x0) * min(max(actual, 0), BAR_MAX) / BAR_MAX, y + 14), fill=(255, 220, 0, 230))
    if asked is not None:
        xa = x0 + (x1 - x0) * min(max(asked, 0), BAR_MAX) / BAR_MAX
        d.rectangle((xa - 2, y - 5, xa + 2, y + 19), fill=(255, 255, 255, 255))
    d.text((26, H - 34), legend, font=F, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return np.asarray(Image.alpha_composite(img, over).convert("RGB"))


def render_plain(step_id: str) -> Path:
    """Task as trained: its own commands, resets and events (pushes off), title + clock HUD only."""
    title, task, ckpt, secs, (dist, az) = CLIPS[step_id]
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    cfg.events.pop("push_robot", None)
    cfg.viewer.width, cfg.viewer.height = W, H
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = dist, -25.0, az
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode="rgb_array"))
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device="cpu")
    runner.load(str(ROOT / "ckpts" / ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    u = env.unwrapped
    u.reset(seed=0)
    obs, fps, path = env.get_observations(), round(1 / u.step_dt), OUT / f"{step_id}.mp4"
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1, quality=None,
                            output_params=["-crf", "27", "-preset", "slow", "-movflags", "+faststart"]) as w, \
            torch.inference_mode():
        for k in range(secs * fps):
            obs, *_ = env.step(policy(obs))
            w.append_data(hud(u.render(), [f"{title}   t {k / fps:4.1f} s", "ball rolled in from the partner's spot"],
                              None, None, ""))
    env.close()
    print(f"{step_id}: {secs} s, {path.stat().st_size / 1e6:.1f} MB")
    return path


def render(step_id: str) -> Path:
    if isinstance(CLIPS[step_id][3], int):
        return render_plain(step_id)
    title, task, ckpt, segs, *cam = CLIPS[step_id]
    dist, az = cam[0] if cam else (0.9, 120.0)
    throttle = task in THROTTLE_TASKS
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    cfg.events.pop("push_robot", None)
    for c in [c for c, t in cfg.curriculum.items() if t.params.get("event_name") == "push_robot"]:
        cfg.curriculum.pop(c)  # push schedule needs the push event
    tw = cfg.commands["twist"]
    tw.resampling_time_range = (1e9, 1e9)  # never pick a random command
    tw.rel_standing_envs = tw.rel_heading_envs = tw.rel_world_envs = tw.rel_forward_envs = 0.0  # else cmd gets overwritten
    for c in ("speed_range", "standing_envs"):  # the checkpoint's step counter would rewrite the command range
        cfg.curriculum.pop(c, None)
    if "head_pose_range" in cfg.curriculum:  # look straight ahead (dribble keeps its own look-down target)
        cfg.curriculum.pop("head_pose_range")
        cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
    tw.debug_vis, tw.viz.scale, tw.viz.z_offset = True, 0.5, 0.15  # arrows 15 cm above the trunk, just over the head
    cfg.viewer.width, cfg.viewer.height = W, H
    if cfg.episode_length_s >= 20:  # lift the training time-out; short episodic tasks keep theirs
        cfg.episode_length_s = sum(s[0] for s in segs) + 10
    cfg.viewer.distance, cfg.viewer.elevation = dist, -25.0
    if step_id in EPISODIC:  # the script resets per attempt; no time-out, no curriculum rewriting the reset params
        event_name, base, _ = EPISODIC[step_id]
        cfg.episode_length_s = sum(s[0] for s in segs) + 10
        for c in [c for c, t in cfg.curriculum.items() if t.params.get("event_name") == event_name]:
            cfg.curriculum.pop(c)
        cfg.events[event_name].params.update(base)

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode="rgb_array"))
    runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device="cpu")
    runner.load(str(ROOT / "ckpts" / ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    u = env.unwrapped
    robot, twist = u.scene["robot"], u.command_manager.get_term("twist")
    heading_task = hasattr(twist, "_target_heading_w")
    can_turn = not heading_task or getattr(twist, "_heading_max", 1) > 0
    ball_dir = hasattr(twist, "_speed")  # BallDirectionCommand: its own update rewrites vel_command_b from these
    hist = deque(maxlen=25)  # 0.5 s of (vx_b, wz, vx_w, vy_w)

    asked = {"vw": np.zeros(2)}  # asked world velocity, set each step below

    def draw(vis):  # replaces mjlab's command arrows: asked (blue) + actual 0.5 s mean velocity (yellow), world frame
        s = twist.cfg.viz.scale * 2.0
        a = robot.data.root_link_pos_w[0].cpu().numpy() + [0, 0, twist.cfg.viz.z_offset * s + 0.01]
        if np.linalg.norm(asked["vw"]) > 1e-3:
            vis.add_arrow(a, a + np.array([*asked["vw"], 0]) * s, color=(0.1, 0.4, 1.0, 0.9), width=0.015)
        if hist:
            vw = np.mean([h[2:] for h in hist], axis=0)
            if np.linalg.norm(vw) > 0.02:
                b = a + [0, 0, 0.005]
                vis.add_arrow(b, b + np.array([vw[0], vw[1], 0]) * s, color=(1.0, 0.9, 0.0, 0.9), width=0.015)
    twist._debug_vis_impl = draw

    u.reset(seed=0)
    if step_id in EPISODIC:
        path = render_attempts(step_id, env, policy, title, segs, az)
        env.close()
        return path
    yaw0 = yaw = yaw_of(robot.data.root_link_quat_w[0])
    unwrapped_yaw, cam_yaw, des_yaw, resets, stats = 0.0, 0.0, 0.0, 0, []  # yaws relative to clip start
    camera = u._offline_renderer._cam
    ends = np.cumsum([s[0] for s in segs])
    fps = round(1 / u.step_dt)
    n = int(ends[-1] * fps)

    def seg_at(k):
        return segs[seg_idx(k)]

    def seg_idx(k):
        return min(int(np.searchsorted(ends, k / fps, side="right")), len(segs) - 1)

    cmd = [0.0, 0.0]  # slewed (forward, turn) actually sent

    def set_cmd(k):
        _, _, fwd_t, turn_t = seg_at(k)
        turn_rate = 1e9 if ball_dir else RAMP["heading" if heading_task else "turn"]
        for i, (tgt, rate) in enumerate(((fwd_t, RAMP["fwd"]), (turn_t, turn_rate))):
            cmd[i] += float(np.clip(tgt - cmd[i], -rate * u.step_dt, rate * u.step_dt))
        fwd, turn = cmd
        twist.vel_command_b[:, 0], twist.vel_command_b[:, 1] = fwd, 0.0
        if ball_dir:
            twist._speed[:] = fwd
        if heading_task:
            twist._target_heading_w[:] = yaw0 + math.radians(turn)
        else:
            twist.vel_command_b[:, 2] = turn

    set_cmd(0)
    obs = env.get_observations()
    path = OUT / f"{step_id}.mp4"
    legend = "blue = asked direction & speed, yellow = actual direction & speed"
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1, quality=None,
                            output_params=["-crf", "27", "-preset", "slow", "-movflags", "+faststart"]) as w, \
            torch.inference_mode():
        for k in range(n):
            set_cmd(k)
            label, (fwd, turn) = seg_at(k)[1], cmd
            if heading_task:
                des_yaw = math.radians(turn) if can_turn else 0.0
            else:
                des_yaw += turn * u.step_dt  # never reset at segment boundaries, so drift accumulates
            hd = yaw0 + des_yaw
            spd = fwd if abs(fwd) > 0.02 else (0.1 if abs(turn) > 1e-3 else 0.0)  # turning on the spot: short arrow along heading
            asked["vw"] = spd * np.array([math.cos(hd), math.sin(hd)])
            obs, _, dones, _ = env.step(policy(obs))
            if dones.any():
                resets += 1
                print(f"  ! episode reset at {k / fps:.1f} s", flush=True)
            y = yaw_of(robot.data.root_link_quat_w[0])
            unwrapped_yaw += math.atan2(math.sin(y - yaw), math.cos(y - yaw))
            yaw = y
            cam_yaw += (unwrapped_yaw - cam_yaw) / 75  # camera follows the heading with a ~1.5 s lag
            camera.azimuth = math.degrees(yaw0 + cam_yaw) + az
            vb, vw = robot.data.root_link_lin_vel_b[0], robot.data.root_link_lin_vel_w[0]
            hist.append((vb[0].item(), robot.data.root_link_ang_vel_b[0, 2].item(), vw[0].item(), vw[1].item()))
            vx, wz = np.mean([h[0] for h in hist]), np.mean([h[1] for h in hist])
            lines = [f"{title}   t {k / fps:4.1f} s", f"now: {label}"]
            if throttle:
                lines.append(f"push throttle {fwd:.2f}   actual {vx:+.2f} m/s")
            else:
                lines.append(f"speed  asked {fwd:+.2f}   actual {vx:+.2f} m/s")
            if not heading_task:
                lines.append(f"turn   asked {turn:+.2f}   actual {wz:+.2f} rad/s")
            lines.append(f"heading asked {math.degrees(des_yaw):+4.0f}°   actual {math.degrees(unwrapped_yaw):+4.0f}°")
            stats.append((seg_idx(k), vx, wz, math.degrees(unwrapped_yaw), math.degrees(des_yaw)))
            w.append_data(hud(u.render(), lines, None if throttle else fwd, vx, legend))
    env.close()
    print(f"{step_id}: {n / fps:.0f} s, {path.stat().st_size / 1e6:.1f} MB, resets {resets}")
    for i, (_, label, *_) in enumerate(segs):  # per-segment summary (last 1.5 s of each)
        rows = [s for s in stats if s[0] == i][-75:]
        print(f"  {label:38s} vx {np.mean([r[1] for r in rows]):+.2f} m/s  wz {np.mean([r[2] for r in rows]):+.2f} rad/s"
              f"  heading {rows[-1][3]:+.0f}° (asked {rows[-1][4]:+.0f}°, error {rows[-1][3] - rows[-1][4]:+.0f}°)")
    return path


def render_attempts(step_id: str, env, policy, title: str, segs: list, az: float) -> Path:
    """Episodic clip: per attempt, reset with that attempt's params, hold still HOLD_S, then run the policy."""
    u = env.unwrapped
    robot, twist = u.scene["robot"], u.command_manager.get_term("twist")
    event_name, _, hold_kind = EPISODIC[step_id]
    ev = u.event_manager.get_term_cfg(event_name).params
    kick = "ball" in u.scene.entities
    ball = u.scene["ball"] if kick else None
    act = u.action_manager.get_term("joint_pos")
    camera = u._offline_renderer._cam
    fps = round(1 / u.step_dt)
    hold_n = round(HOLD_S * fps)
    mark = {}  # kick: ball start + target direction (world)

    def draw(vis):  # green = kick target from the ball's start, yellow = the ball's path so far
        if "b0" in mark:
            a = np.array([*mark["b0"], 0.012])
            vis.add_arrow(a, a + np.array([*mark["dir"], 0]) * 0.35, color=(0.1, 0.85, 0.2, 0.9), width=0.012)
            b = ball.data.root_link_pos_w[0, :2].cpu().numpy()
            if np.linalg.norm(b - mark["b0"]) > 0.03:
                vis.add_arrow(a + [0, 0, 0.004], np.array([*b, 0.016]), color=(1.0, 0.9, 0.0, 0.9), width=0.012)
    twist._debug_vis_impl = draw

    path = OUT / f"{step_id}.mp4"
    legend = ("green = kick target (straight ahead), yellow = where the ball went" if kick else
              f"each attempt: dropped, held still {HOLD_S:g} s, then the policy gets up")
    what = "kick" if kick else "get-up"
    n_total, summary = 0, []
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1, quality=None,
                            output_params=["-crf", "27", "-preset", "slow", "-movflags", "+faststart"]) as w, \
            torch.inference_mode():
        for i, (secs, label, params) in enumerate(segs):
            ev.update(params)
            torch.manual_seed(i)
            u.reset()
            obs = env.get_observations()
            hd = cam_yaw = heading_of(robot.data.root_link_quat_w[0])
            hold = (robot.data.joint_pos[:, act.target_ids] - act.offset
                    + robot.data.encoder_bias[:, act.target_ids]) / act.scale
            if kick:
                mark["b0"] = ball.data.root_link_pos_w[0, :2].cpu().numpy().copy()
                mark["dir"] = np.array([math.cos(hd), math.sin(hd)])
            up_at, top, ang = None, 0.0, None
            for k in range(round(secs * fps)):
                held = k < hold_n
                if held and hold_kind == "pause":
                    dones = torch.zeros(1)
                else:
                    obs, _, dones, _ = env.step(hold if held else policy(obs))
                if dones.any():
                    print(f"  ! unplanned episode reset in attempt {i + 1} at {k / fps:.1f} s", flush=True)
                h = heading_of(robot.data.root_link_quat_w[0])
                hd += math.atan2(math.sin(h - hd), math.cos(h - hd))
                cam_yaw += (hd - cam_yaw) / 75  # camera follows the heading with a ~1.5 s lag
                camera.azimuth = math.degrees(cam_yaw) + az
                lines = [f"{title}   t {(n_total + k) / fps:4.1f} s", f"{what} {i + 1}/{len(segs)}: {label}"]
                if kick:
                    d = ball.data.root_link_pos_w[0, :2].cpu().numpy() - mark["b0"]
                    spd = float(torch.linalg.norm(ball.data.root_link_lin_vel_w[0, :2]))
                    top = max(top, spd)
                    if np.linalg.norm(d) > 0.03:
                        f = mark["dir"]
                        ang = math.degrees(math.atan2(f[0] * d[1] - f[1] * d[0], f @ d))
                    lines.append("now: standing, ball placed (policy waits)" if held else "now: policy on, kick")
                    lines.append(f"target straight ahead (+0°)   ball {spd:.2f} m/s, "
                                 + ("—" if ang is None else f"{ang:+.0f}° ({'left' if ang > 0 else 'right'})"))
                else:
                    z = robot.data.root_link_pos_w[0, 2].item()
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -robot.data.projected_gravity_b[0, 2].item()))))
                    still = robot.data.joint_vel.abs().max().item() < 1.0  # up = upright and the motion finished
                    if not held and up_at is None and z > 0.105 and tilt < 15 and still:
                        up_at = (k - hold_n) / fps
                    lines.append(f"now: lying still (policy off for {HOLD_S:g} s)" if held else
                                 "now: policy on, getting up" if up_at is None else
                                 f"now: standing (up {up_at:.1f} s after policy on)")
                    lines.append(f"trunk height {z:.3f} m (stand 0.115)   tilt {tilt:3.0f}°")
                w.append_data(hud(u.render(), lines, None, None, legend))
            n_total += round(secs * fps)
            if kick:
                d = ball.data.root_link_pos_w[0, :2].cpu().numpy() - mark["b0"]
                summary.append(f"  {label:30s} ball {ang if ang is not None else float('nan'):+.0f}° off target, "
                               f"top {top:.2f} m/s, {np.linalg.norm(d):.2f} m travelled")
            else:
                summary.append(f"  {label:30s} " + (f"up {up_at:.1f} s after policy on" if up_at is not None else "NOT up")
                               + f", end height {z:.3f} m tilt {tilt:.0f}°")
    print(f"{step_id}: {n_total / fps:.1f} s, {path.stat().st_size / 1e6:.1f} MB")
    print("\n".join(summary))
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[1:] or CLIPS:
        render(s)
