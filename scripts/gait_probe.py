"""Walking or gliding? Roll a roller policy out at a fixed push command and measure
how its skates move. Gliding: a grounded skate rolls along at ~body speed.
Walking: a grounded skate is planted (~0 speed) while the body moves over it.

  uv run scripts/gait_probe.py <ckpt.pt> <cmd_x> [TASK]     # CPU, 64 envs, 10 s
"""
import sys
from dataclasses import asdict

import torch
from tensordict import TensorDict

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks import mdp

ckpt, cmd = sys.argv[1], float(sys.argv[2])
TASK = sys.argv[3] if len(sys.argv) > 3 else "Mjlab-Velocity-Flat-MicroDuck-Rollers"
N = 64
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = N
cfg.commands["twist"].ranges.lin_vel_x = (cmd, cmd)
cfg.commands["twist"].rel_standing_envs = 0.0
for k in ("speed_range", "standing_envs"):  # these curricula overwrite the fixed command
    cfg.curriculum.pop(k, None)
cfg.events.pop("push_robot", None)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
u = env.unwrapped
robot, sensor = u.scene["robot"], u.scene["feet_ground_contact"]
sites = robot.find_sites(("left_foot", "right_foot"))[0]

obs = TensorDict(u.reset(seed=0)[0], batch_size=[N])
n_contact, body_v, ratio, lifts, steps, prev = [], [], [], 0, 0, None
rolling, slip = [], []
air = torch.zeros(N, 2)
with torch.inference_mode():
    for t in range(500):  # 10 s at 50 Hz
        obs, _, _, _ = env.step(policy(obs))
        if t < 100:  # skip the 2 s launch
            continue
        c = sensor.data.current_contact_time > 0  # (N, 2) left, right
        if prev is not None:
            lifts += (prev & ~c).sum().item()
            steps += (~prev & c & (air >= 5)).sum().item()  # touchdown after >= 0.1 s airborne
        air = torch.where(c, 0, air + 1)
        prev = c
        v_body = robot.data.root_link_lin_vel_w[:, :2].norm(dim=1)
        v_foot = robot.data.site_lin_vel_w[:, sites, :2].norm(dim=2)
        n_contact.append(c.sum(1).float())
        moving = v_body > 0.1
        if moving.any():
            rolling.append(mdp._stance_rolling(u, "feet_ground_contact")[moving])
            slip.append(mdp.wheel_slip_cost(u, "feet_ground_contact")[moving])
        body_v.append(v_body)
        g = c & (v_body > 0.1)[:, None]
        if g.any():
            ratio.append(v_foot[g] / v_body[:, None].expand_as(v_foot)[g])
n, s = torch.stack(n_contact), torch.cat(ratio)
print(f"cmd_x={cmd}  body speed {torch.stack(body_v).mean():.2f} m/s")
print(f"time with 0/1/2 skates down: {[f'{(n == k).float().mean():.0%}' for k in (0, 1, 2)]}")
print(f"grounded-skate speed / body speed: median {s.median():.2f}  "
      f"(planted <0.3: {(s < 0.3).float().mean():.0%}, rolling >0.7: {(s > 0.7).float().mean():.0%})")
print(f"foot lifts per second per robot: {lifts / N / 8:.2f}  (real steps, >=0.1 s in the air: {steps / N / 8:.2f})")
print(f"wheels of the grounded skate roll at {torch.cat(rolling).mean():.0%} of body speed (1 = skating, 0 = planted); "
      f"slip cost {torch.cat(slip).mean():.4f}")
