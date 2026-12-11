#!/usr/bin/env python3
"""Print a table of play.py JSON results.

  uv run scripts/football/game/eval_summary.py football/eval/final/*_cpu.json
"""
import json
import os
import sys


def main():
    print(f"{'matchup':58s} {'n':>3s}  {'win':>5s} {'draw':>5s} {'loss':>5s}  {'goals':>11s}  "
          f"{'diff':>13s}  {'ball_x':>6s}  {'falls':>9s}")
    for p in sys.argv[1:]:
        s = json.load(open(p))["summary"]
        tag = os.path.basename(p).removesuffix(".json")
        print(f"{tag:58s} {s['matches']:3d}  {s['blue_win']:5.2f} {s['draw']:5.2f} {s['blue_loss']:5.2f}  "
              f"{s['blue_goals_per_match']:5.2f}-{s['red_goals_per_match']:<5.2f}  "
              f"{s['goal_diff_per_match']:+6.2f} ± {s['goal_diff_sem']:4.2f}  {s['mean_ball_x_blue_attack']:+6.2f}  "
              f"{s['blue_falls_per_match']:4.2f}-{s['red_falls_per_match']:<4.2f}")


if __name__ == "__main__":
    main()
