#!/usr/bin/env python3
"""Get-up / board-stuck check: scripted vs scripted with one walker, per-robot tilt traces.

  uv run scripts/football/game/getup_check.py --walker avgvx [--walker avgvx-unstick ...] \
      [--worlds 256] [--duration 120] [--seed 11]

Per walker (same seed): goals per match, falls per team-match (tilt > 60 deg, the game's
fall count), share of robot-time in the get-up policy, get-up bouts per match and their
length, unsticks per match (WalkerSpec.getup_max_s), and the board-stuck measure of the
11 Dec diagnosis: robots leaning > 25 deg at 60 s / at the end, and how many of those
are within 5 cm of a board. GPU0 only.
"""
import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab_microduck.football.gpu_env import GpuEnvCfg, GpuFootballEnv, scripted_team_t  # noqa: E402
from mjlab_microduck.football.gpu_physics import GpuPhysicsCfg  # noqa: E402


def board_gap(env, pos):
    return np.minimum(env.pitch.L2 - np.abs(pos[..., 0]), env.pitch.W2 - np.abs(pos[..., 1]))


def run(walker, W, duration, seed):
    env = GpuFootballEnv(GpuEnvCfg(episode_s=duration, random_kickoff_prob=0.0, stagger=False,
                                   physics=GpuPhysicsCfg(num_worlds=W, seed=seed, walker=walker)))
    env.reset_all()
    env.t.zero_()
    ph = env.phys
    tilt, rec = [], []

    def cb(p):
        o = p._ll_obs()
        tilt.append(torch.rad2deg(torch.acos((-o[..., 5]).clamp(-1, 1))).to(torch.float16).cpu())
        rec.append(p.recovering.clone().cpu())

    falls = torch.zeros(W, 2, device=ph.device)
    lean60 = None
    steps = int(round(duration / 0.2))
    for k in range(steps):
        st = env.state()
        _, _, _, _, info = env.step(torch.cat([scripted_team_t(st, 0, env.pitch), scripted_team_t(st, 1, env.pitch)], 1),
                                    callback=cb)
        falls += info["falls_team"].float()
        if k == steps // 2 - 1:
            lean60 = (tilt[-1].float().numpy() > 25, board_gap(env, env.state()["pos"].cpu().numpy()))
    T = torch.stack(tilt).float().numpy()            # (S, W, R)
    Rc = torch.stack(rec).numpy()
    bouts = []
    for w in range(W):
        for r in range(T.shape[2]):
            d = np.diff(np.r_[0, Rc[:, w, r].astype(int), 0])
            bouts += [(s1 - s0) * 0.02 for s0, s1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    b = np.array(bouts) if bouts else np.zeros(1)
    lean_end = T[-1] > 25
    gap_end = board_gap(env, env.state()["pos"].cpu().numpy())
    n = lean_end.size
    out = dict(
        walker=str(walker), worlds=W, duration=duration, seed=seed,
        goals_per_match=float(env.score.sum(1).float().mean()),
        falls_per_team_match=float(falls.mean()),
        getup_time_share=float(Rc.mean()),
        getup_s_per_team_match=float(ph.recover_steps.sum() * 0.02 / (2 * W)),
        bouts_per_match=len(bouts) / W, bout_s_p50=float(np.percentile(b, 50)), bout_s_p90=float(np.percentile(b, 90)),
        bout_s_max=float(b.max()),
        unsticks_per_match=float(ph.unsticks.sum() / W),
        lean_at_half=float(lean60[0].mean()), lean_at_half_board=float((lean60[0] & (lean60[1] < 0.05)).mean()),
        lean_at_end=float(lean_end.mean()), lean_at_end_board=float((lean_end & (gap_end < 0.05)).mean()),
        in_getup_at_end=float(Rc[-1].mean()), robot_time_leaning=float(np.mean(T > 25)),
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", action="append", required=True)
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = []
    for wk in a.walker:
        r = run(wk, a.worlds, a.duration, a.seed)
        res.append(r)
        print(f"{wk:26s} goals {r['goals_per_match']:.2f} | falls/team {r['falls_per_team_match']:.2f} | "
              f"getup {r['getup_time_share']:.3f} of time, {r['getup_s_per_team_match']:.1f} s/team, "
              f"{r['bouts_per_match']:.1f} bouts/match (p50 {r['bout_s_p50']:.2f} p90 {r['bout_s_p90']:.2f} "
              f"max {r['bout_s_max']:.0f} s) | unsticks {r['unsticks_per_match']:.1f}/match | leaning>25 "
              f"@half {r['lean_at_half']:.3f} (board {r['lean_at_half_board']:.3f}) @end {r['lean_at_end']:.3f} "
              f"(board {r['lean_at_end_board']:.3f}) | in get-up @end {r['in_getup_at_end']:.3f} | "
              f"time leaning {r['robot_time_leaning']:.3f}", flush=True)
    if a.json:
        import json
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1)
