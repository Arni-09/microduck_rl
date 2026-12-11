#!/usr/bin/env python3
"""Evaluate a run's checkpoints as they appear (GPU tournament vs the scripted team).

  uv run scripts/football/game/gpu_watch.py \
      --run football/runs/gpu-selfplay-from-v4-it950 --every 30 --final 1250

Appends one row per checkpoint to football/eval/gpu/<run>_curve.csv (fixed seeds; the
GPU game is NOT run-to-run deterministic: the same command gave +1.08 and +1.24 for
model_1250, so rows are not paired). Exits after evaluating --final. Pass the run's
--walker / --n-per-team / --pitch. GPU0 only: running it next to a training run slows both.
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from gpu_play import add_game_args, fmt, game_kw, play  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--start", type=int, default=950)
    ap.add_argument("--final", type=int, required=True)
    ap.add_argument("--matches", type=int, default=512)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--opponent", default="scripted")
    ap.add_argument("--seed", type=int, default=7000)
    add_game_args(ap)
    a = ap.parse_args()
    name = os.path.basename(a.run.rstrip("/"))
    out = f"football/eval/gpu/{name}_curve.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {int(r["iter"]) for r in csv.DictReader(f)}
    while True:
        cks = {int(re.findall(r"model_(\d+)\.pt", p)[0]): p for p in glob.glob(os.path.join(a.run, "model_*.pt"))}
        todo = sorted(i for i in cks if i not in done and ((i - a.start) % a.every == 0 or i == a.final))
        for i in todo:
            time.sleep(5)   # let the save finish
            s, _ = play(cks[i], a.opponent, a.matches, a.duration, seed=a.seed, **game_kw(a))
            new = not os.path.exists(out)
            with open(out, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["iter", "opponent", "matches", "win", "draw", "loss", "gf", "ga", "diff", "diff_sem",
                                "ball_x", "falls_for", "falls_against", "possession", "time"])
                w.writerow([i, a.opponent, s["matches"], s["blue_win"], s["draw"], s["blue_loss"],
                            s["blue_goals_per_match"], s["red_goals_per_match"], s["goal_diff_per_match"],
                            s["goal_diff_sem"], s["mean_ball_x_blue_attack"], s["blue_falls_per_match"],
                            s["red_falls_per_match"], s["blue_possession"], time.strftime("%H:%M")])
            print(fmt(f"it {i} vs {a.opponent}", s), flush=True)
            done.add(i)
            if i == a.final:
                return
        time.sleep(60)


if __name__ == "__main__":
    main()
