"""Pass exam: per checkpoint and stage, how many rolled passes come back toward the passer.

    .venv-metal/bin/python scripts/football/pass_exam.py <ckpt.pt> [<ckpt.pt> ...]      (EXAM_SEED, EXAM_REPS, default 0 / 64)

Rows = PASS_STAGES (±20° / ±45° / ±90°) + a dead-centre row (bearing 0, no aim noise: mirror-loss hesitation check).
Per row: returned (pass paid: ball left 0.35 m after coming within 0.25 m, moving toward the passer), within 20° of the
passer, mean exit speed toward it, falls. 7.8 s per row (one episode, stopped before the 8 s timeout reset).
"""
import math
import os
import sys
from dataclasses import asdict

from exam_device import DEV, use_exam_device  # first: EXAM_DEVICE=cuda pins the process to GPU0

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_pass_env_cfg import PASS_STAGES

T = "Mjlab-Pass-Flat-MicroDuck"
REPS = int(os.environ.get("EXAM_REPS", 64))
ROWS = [(f"±{s['bearing_deg']:.0f}°", {k: v for k, v in s.items() if k != "step"}) for s in PASS_STAGES]
ROWS.append(("centre", {**ROWS[0][1], "bearing_deg": 0.0, "aim_noise": 0.0}))


def main(ckpts):
    use_exam_device()
    torch.manual_seed(int(os.environ.get("EXAM_SEED", 0)))
    N = REPS * len(ckpts)
    cfg = load_env_cfg(T, play=True)
    cfg.scene.num_envs, cfg.sim.njmax = N, 150
    cfg.events.pop("push_robot")
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=DEV))
    u = env.unwrapped
    pols = []
    for c in ckpts:
        runner = load_runner_cls(T)(env, asdict(load_rl_cfg(T)), device=DEV)
        runner.load(c, load_cfg={"actor": True}, strict=True, map_location=DEV)
        pols.append(runner.get_inference_policy(device=DEV))
    robot, ball = u.scene["robot"], u.scene["ball"]
    ev = u.event_manager.get_term_cfg("reset_pass_ball").params
    for name, params in ROWS:
        ev.update({"aim_noise": 0.03, **params})
        env.reset()
        obs = env.get_observations()
        st = mdp._pass_state(u)
        target = st["target_w"].clone()
        ret, err, spd, fell = (torch.zeros(N, dtype=torch.bool), torch.full((N,), math.pi), torch.zeros(N),
                               torch.zeros(N, dtype=torch.bool))
        for _ in range(390):
            with torch.no_grad():
                a = torch.cat([p(obs[i * REPS:(i + 1) * REPS]) for i, p in enumerate(pols)])
            was = st["done"].clone()
            obs, *_ = env.step(a)
            new = st["done"] & ~was
            v = ball.data.root_link_lin_vel_w[:, :2]
            along = v[:, 0] * torch.cos(target) + v[:, 1] * torch.sin(target)
            e = torch.atan2(-v[:, 0] * torch.sin(target) + v[:, 1] * torch.cos(target), along).abs()
            ret |= new & (along > 0.05)
            err = torch.where(new, e, err)
            spd = torch.where(new, along, spd)
            fell |= robot.data.projected_gravity_b[:, 2] > -0.5
        for i, c in enumerate(ckpts):
            s = slice(i * REPS, (i + 1) * REPS)
            r = ret[s]
            print(f"{os.path.basename(c):>16} {name:>7}: returned {r.float().mean():.0%}, "
                  f"≤20° {(r & (err[s] < math.radians(20))).float().mean():.0%}, "
                  f"exit {spd[s][r].mean() if r.any() else 0:.2f} m/s, dir err {math.degrees(err[s][r].mean()) if r.any() else float('nan'):.0f}°, "
                  f"falls {fell[s].float().mean():.0%}")


if __name__ == "__main__":
    main(sys.argv[1:])
