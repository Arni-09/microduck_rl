"""Watch a kick policy in the browser (viser): works over SSH, nothing is rendered on this machine.

  uv run scripts/football/watch_kick.py <ckpt.pt> [--aim DEG | --aim random] [--walk] [--envs N] [--task TASK] [--port 8080]

Then on your laptop:  ssh -L 8080:localhost:8080 <this machine>   and open http://localhost:8080

Every robot kicks once per 5 s episode, then resets with a new ball placement (training range: ±2.5 cm forward,
±4 cm sideways). --aim: target direction in degrees (+ = left), fixed for every robot (default 0), or random ±15°.
--walk: every robot starts from a recorded walker handover state instead of a clean stand. No shoves.
Default task Mjlab-BallKickAim-Flat-MicroDuck (same network for the WalkStart twin).
"""
import argparse
import math
from dataclasses import asdict

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.viewer import ViserPlayViewer
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_aim_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--aim", default="0")
ap.add_argument("--walk", action="store_true")
ap.add_argument("--envs", type=int, default=8)
ap.add_argument("--task", default="Mjlab-BallKickAim-Flat-MicroDuck")
ap.add_argument("--port", type=int, default=8080)
a = ap.parse_args()

cfg = make_microduck_ball_kick_aim_env_cfg(play=True, walk_start=a.walk)
cfg.scene.num_envs = a.envs
cfg.events.pop("push_robot", None)
for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") == "push_robot"]:
    del cfg.curriculum[k]
if a.walk:
    cfg.events["walk_start"].params["prob"] = 1.0
if a.aim != "random":
    aim = math.radians(float(a.aim))

    def fixed_aim(env, env_ids, **_):
        mdp.kick_aim_reset(env, env_ids, aim_range_deg=0.0)
        env._kick_aim[env_ids] = aim
        kd = mdp._ball_kick_dir(env)
        x, y = kd[env_ids, 0].clone(), kd[env_ids, 1].clone()
        kd[env_ids, 0], kd[env_ids, 1] = math.cos(aim) * x - math.sin(aim) * y, math.sin(aim) * x + math.cos(aim) * y
    cfg.events["kick_aim"].func, cfg.events["kick_aim"].params = fixed_aim, {}

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
runner = load_runner_cls(a.task)(env, asdict(load_rl_cfg(a.task)), device="cpu")
runner.load(a.ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
for name in env.unwrapped.command_manager.active_terms:  # the twist slot is ~0 here: its GUI slider asserts on it
    env.unwrapped.command_manager.get_term(name).create_gui = lambda *_, **__: None
print(f"\nOpen http://localhost:{a.port} (from your laptop: ssh -L {a.port}:localhost:{a.port} <this machine>)\n")
import viser  # noqa: E402
ViserPlayViewer(env, policy, viser_server=viser.ViserServer(port=a.port, label="microduck kick")).run()
