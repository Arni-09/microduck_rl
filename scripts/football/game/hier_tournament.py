#!/usr/bin/env python3
"""Hierarchical-team tournament (card t_c147b485): every row of ROWS on seeds 7000 and 8000, sides swapped
inside each run (gpu_play.play), one GPU job at a time. Resumable: rows already in the JSONL are skipped.

  uv run scripts/football/game/hier_tournament.py [--out football/eval/hier/tournament.jsonl] [--only A,B]

Row = (id, blue, red, matches per seed, kwargs for play: walker / blue_walker / red_walker / n_per_team).
hier and the avgvx opponents run on avgvx-guard (board guard 0.10 m); velstand opponents on velstand.
"""
import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from gpu_play import fmt, fmt_skills, play  # noqa: E402

G = "avgvx-guard"
M1250 = "football/runs/gpu-selfplay-from-v4-it950/model_1250.pt"
ROWS = [
    # main grid: hierarchical scripted vs everything
    ("A", "hier", "scripted", 256, dict(walker=G)),
    ("B", "hier", "scripted", 256, dict(walker=G, red_walker="velstand")),
    ("C", "hier", "stand", 256, dict(walker=G)),
    ("D", "hier", "random", 256, dict(walker=G)),
    ("E", "hier", M1250, 256, dict(walker=G)),
    # ablation: which skill carries the gain
    ("F", "hier-kick", "scripted", 128, dict(walker=G)),
    ("G", "hier-dribble", "scripted", 128, dict(walker=G)),
    # walk-only scripted baselines on the same walkers
    ("H", "scripted", "stand", 128, dict(walker=G)),
    ("I", "scripted", "random", 128, dict(walker=G)),
    ("J", "scripted", M1250, 128, dict(walker=G)),
    ("K", "scripted", "scripted", 128, dict(walker=G, red_walker="velstand")),
    # team sizes
    ("L", "hier", "scripted", 256, dict(walker=G, n_per_team=1)),
    ("M", "hier", "scripted", 256, dict(walker=G, n_per_team=2)),
    # added after F/G (kick-only ~0, dribble-only +1.7 > full hier +1.0): which scripted hierarchy is the BC teacher
    ("N", "hier-dribble", M1250, 256, dict(walker=G)),
    ("O", "hier:shoot_range=0.8", "scripted", 128, dict(walker=G)),
]
SEEDS = (7000, 8000)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="football/eval/hier/tournament.jsonl")
    ap.add_argument("--only", default=None, help="comma-separated row ids")
    ap.add_argument("--duration", type=float, default=120.0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["row"], r["seed"]))
    only = set(a.only.split(",")) if a.only else None
    for rid, blue, red, n, kw in ROWS:
        if only and rid not in only:
            continue
        for seed in SEEDS:
            if (rid, seed) in done:
                continue
            t0 = time.time()
            s, _ = play(blue, red, n, a.duration, seed, **kw)
            s["wall_s"] = time.time() - t0
            tag = f"{rid} {blue} vs {red} {kw} s{seed}"
            print(fmt(tag, s), f"| {s['wall_s']:.0f} s", flush=True)
            sk = fmt_skills(s)
            if sk:
                print(sk, flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(dict(row=rid, seed=seed, blue=blue, red=red, kw=kw, summary=s)) + "\n")
            gc.collect()
            torch.cuda.empty_cache()
