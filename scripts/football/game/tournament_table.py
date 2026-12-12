"""Hier tournament JSONL -> markdown tables (per row: both seeds side by side)."""
import json
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "football/eval/hier/tournament.jsonl"
rows = defaultdict(dict)
meta = {}
for line in open(path):
    r = json.loads(line)
    rows[r["row"]][r["seed"]] = r["summary"]
    meta[r["row"]] = r


def opp(r):
    red = r["red"].split("/")[-1].replace(".pt", "")
    w = r["kw"].get("red_walker") or r["kw"].get("walker")
    return f"{red} ({w})"


def size(r):
    n = r["kw"].get("n_per_team", 3)
    return f"{n}v{n}"


print("| row | blue | red | size | goal diff s7000 / s8000 | goals for-against | W/D/L | falls blue-red | possession | n/seed |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k in sorted(rows):
    r, ss = meta[k], rows[k]
    sd = [ss[s] for s in sorted(ss)]
    diff = " / ".join(f"{s['goal_diff_per_match']:+.2f} ± {s['goal_diff_sem']:.2f}" for s in sd)
    gf = sum(s["blue_goals_per_match"] for s in sd) / len(sd)
    ga = sum(s["red_goals_per_match"] for s in sd) / len(sd)
    w = sum(s["blue_win"] for s in sd) / len(sd)
    d = sum(s["draw"] for s in sd) / len(sd)
    lo = sum(s["blue_loss"] for s in sd) / len(sd)
    fb = sum(s["blue_falls_per_match"] for s in sd) / len(sd)
    fr = sum(s["red_falls_per_match"] for s in sd) / len(sd)
    po = sum(s["blue_possession_share"] for s in sd) / len(sd)
    nan = sum(s.get("nan_worlds", 0) for s in sd)
    print(f"| {k} | {r['blue']} | {opp(r)} | {size(r)} | {diff} | {gf:.2f}-{ga:.2f} | {w:.2f}/{d:.2f}/{lo:.2f} | "
          f"{fb:.2f}-{fr:.2f} | {po:.2f} | {sd[0]['matches']}" + (f" (NaN worlds {nan})" if nan else "") + " |")

print()
print("| row | blue | red | kicks/match | launched | on goal | kick goals | within 10° | line-up s | timeouts | ball gone | interrupted | dribbles | time: dribble / line-up / kick |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for k in sorted(rows):
    r, ss = meta[k], rows[k]
    sk = [ss[s].get("blue_skills") for s in sorted(ss)]
    if not sk[0] or (sk[0]["kick_requests"] == 0 and sk[0]["dribble_starts"] == 0):
        continue
    m = lambda key: sum(x[key] for x in sk) / len(sk)
    ts = lambda p: sum(x["time_share"][p] for x in sk) / len(sk)
    print(f"| {k} | {r['blue']} | {opp(r)} | {m('kicks'):.2f} | {m('kicks_launched'):.2f} | {m('shots_on_goal'):.2f} | "
          f"{m('kick_goals'):.2f} | {m('kick_dir_within_10_share'):.0%} | {m('lineup_s_mean'):.1f} | {m('lineup_timeouts'):.2f} | "
          f"{m('ball_gone'):.2f} | {m('interrupted'):.2f} | {m('dribble_starts'):.1f} | "
          f"{ts('dribble'):.3f} / {ts('lineup'):.3f} / {ts('kick'):.3f} |")
