#!/usr/bin/env python3
"""GPU twin of calibrate.py twist/roll: does the walker respond to each
twist command on the GPU the way it does on the CPU (football/calib/*.npz)?

  uv run scripts/football/game/gpu_calibrate.py --reps 16
"""
import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from calibrate import N_PER_SIM, twist_grid  # noqa: E402

from mjlab_microduck.football.gpu_physics import GpuFootballPhysics, GpuPhysicsCfg  # noqa: E402


def summarize(C, POS, YAW, FALL, dt=0.1, t_from=2.0):
    t0 = int(t_from / dt)
    rows = {}
    for c, p, y, f in zip(C, POS, YAW, FALL):
        yu = np.unwrap(y)
        dp = np.diff(p[t0:], axis=0) / dt
        yy = yu[t0:-1]
        vb = np.stack([np.cos(yy) * dp[:, 0] + np.sin(yy) * dp[:, 1],
                       -np.sin(yy) * dp[:, 0] + np.cos(yy) * dp[:, 1]], 1).mean(0)
        wz = (yu[-1] - yu[t0]) / (dt * (len(yu) - 1 - t0))
        rows.setdefault(tuple(float(x) for x in np.round(np.asarray(c, np.float64), 3)), []).append((vb[0], vb[1], wz, float(f.any())))
    return {k: np.array(v) for k, v in rows.items()}


def run_gpu_twist(reps, T=6.0, device="cuda:0", walker="velstand", cmds=None):
    cmds = twist_grid() if cmds is None else list(cmds)
    chunks = [cmds[i:i + N_PER_SIM] for i in range(0, len(cmds), N_PER_SIM)]
    chunks[-1] = chunks[-1] + [(0.0, 0.0, 0.0)] * (N_PER_SIM - len(chunks[-1]))
    W = len(chunks) * reps
    g = GpuFootballPhysics(GpuPhysicsCfg(num_worlds=W, n_players=N_PER_SIM, walls=False, device=device, seed=1,
                                         walker=walker))
    starts = torch.tensor([(0.0, 1.0 * (i - N_PER_SIM / 2), 0.0) for i in range(N_PER_SIM)], device=device)
    ball = torch.tensor([[0.0, 50.0]], device=device).expand(W, -1)
    g.reset(torch.arange(W, device=device), players=starts.expand(W, -1, -1).clone(), ball=ball.clone())
    tw = torch.tensor([chunks[w % len(chunks)] for w in range(W)], dtype=torch.float32, device=device)
    P, Y, Fa = [], [], []
    for _ in range(int(T / 0.1)):
        g.hl_step(tw, n_ll=5)
        s = g.state()
        P.append(s["pos"].cpu().numpy()); Y.append(s["yaw"].cpu().numpy()); Fa.append(s["fallen"].cpu().numpy())
    P, Y, Fa = np.stack(P, 2), np.stack(Y, 2), np.stack(Fa, 2)        # (W, R, T, ...)
    C = tw.cpu().numpy().reshape(-1, 3)
    return summarize(C, P.reshape(-1, *P.shape[2:]), Y.reshape(-1, Y.shape[2]), Fa.reshape(-1, Fa.shape[2]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--cpu-npz", default="football/calib/twist.npz")
    ap.add_argument("--walker", default=None,
                    help="GPU only: measure this walker (football/walkers.py) through the game's 12 actions")
    ap.add_argument("--json", default=None, help="with --walker: write the table here")
    a = ap.parse_args()
    if a.walker:
        from mjlab_microduck.football import field as F
        res = run_gpu_twist(a.reps, walker=a.walker, cmds=F.ACTIONS)
        print(f"walker {a.walker}: {a.reps} robots x 6 s per command, mean over t > 2 s (+- 2 SE)")
        print(f"{'#':>2} {'command vx vy wz':>19} | {'vx':>14} {'vy':>14} {'wz':>14} | falls")
        rows = []
        for k, c in enumerate(F.ACTIONS):
            v = res[tuple(float(x) for x in np.round(np.asarray(c, np.float64), 3))]
            m, se = v[:, :3].mean(0), 2 * v[:, :3].std(0, ddof=1) / np.sqrt(len(v))
            print(f"{k:2d} {c[0]:6.2f}{c[1]:6.2f}{c[2]:6.2f}  | " + " ".join(f"{m[i]:+7.3f}+-{se[i]:.3f}" for i in range(3))
                  + f" | {v[:, 3].mean():.2f}")
            rows.append(dict(action=k, cmd=list(c), mean=m.tolist(), two_se=se.tolist(), fall_rate=float(v[:, 3].mean()),
                             n=len(v)))
        if a.json:
            import json
            os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
            json.dump(dict(walker=a.walker, reps=a.reps, rows=rows), open(a.json, "w"), indent=1)
        sys.exit(0)
    z = np.load(a.cpu_npz)
    cpu = summarize(z["cmd"], z["pos"], z["yaw"], z["fallen"], dt=float(z["dt"]))
    gpu = run_gpu_twist(a.reps)
    print(f"{'command vx vy wz':>21} | {'CPU vx vy wz (n)':>27} | {'GPU vx vy wz (n)':>27} | falls cpu/gpu")
    errs = []
    for c, v in cpu.items():
        gv = gpu[c]
        mc, mg = v[:, :3].mean(0), gv[:, :3].mean(0)
        errs.append(np.abs(mc - mg))
        print(f"{c[0]:6.2f}{c[1]:6.2f}{c[2]:6.2f}   | {mc[0]:7.3f}{mc[1]:7.3f}{mc[2]:7.3f} ({len(v):2d}) | "
              f"{mg[0]:7.3f}{mg[1]:7.3f}{mg[2]:7.3f} ({len(gv):3d}) | {v[:, 3].mean():.2f} / {gv[:, 3].mean():.2f}")
    e = np.array(errs)
    print(f"mean |CPU-GPU| over commands: vx {e[:, 0].mean():.3f} m/s, vy {e[:, 1].mean():.3f} m/s, wz {e[:, 2].mean():.3f} rad/s")
