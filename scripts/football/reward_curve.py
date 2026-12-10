"""Reward-curve verdict: is training still improving, flat, or getting worse? (wandb, no GPU)

  uv run scripts/football/reward_curve.py <run> [<run-c2> ...] [--window 100] [--png out.png]

<run> = substring of the wandb display name; pass a run and its continuations in order and they are
read as one curve (each keeps its own iteration numbers). Read this next to the skill exam, never
instead of it: the exam says what the robot does, this says whether more iterations can change it.

What it does, per run segment:
- Drops the start-up ramp. Mean reward only counts finished episodes, so for the first
  episode_length / num_steps_per_env iterations (20 s / 24 steps ≈ 42 it) it climbs from ~0 even
  for a fully trained policy (and again after every resume). The ramp ends when
  Train/mean_episode_length first reaches 90% of its late-run median.
- Fits a line to the last --window iterations, using 10-iteration block means so neighbouring
  iterations don't count as independent evidence. Reports the change per 100 iterations ± 2 SE.
- Verdict per curve: RISING / FALLING when the whole ±2 SE band is beyond ±1% of the curve's level
  per 100 it (and ±0.005 absolute, so terms near 0 don't flip on noise); otherwise FLAT.
  Error metrics (Metrics/twist/*) count lower = better.
"""
import argparse
import math
import re

import numpy as np

MAIN = "Train/mean_reward"
LEN = "Train/mean_episode_length"
BLOCK = 10
REL_TOL, ABS_TOL = 0.01, 0.005  # per 100 iterations
LOWER_IS_BETTER = re.compile(r"^Metrics/twist/error|^Episode_Termination/(?!time_out)")


def fetch(name):
    import wandb

    runs = [r for r in wandb.Api().runs("arni09-equi/mjlab_microduck",
                                         filters={"display_name": {"$regex": re.escape(name)}})]
    exact = [r for r in runs if r.name.endswith(name)]
    runs = exact or runs
    if len(runs) != 1:
        raise SystemExit(f"'{name}' matches {len(runs)} runs: {[r.name for r in runs]}")
    r = runs[0]
    keys = [k for k in r.summary.keys() if k.startswith(("Train/", "Episode_Reward/", "Episode_Termination/",
                                                          "Metrics/twist/", "Policy/", "Curriculum/"))]
    rows = list(r.scan_history(keys=["_step", *keys], page_size=2000))
    if not rows:  # scan_history drops rows missing any key; fall back to the sampled history
        rows = r.history(samples=100000, keys=keys, pandas=False)
    rows.sort(key=lambda d: d["_step"])
    return r.name, r.state, keys, rows


def series(rows, key):
    x = np.array([d["_step"] for d in rows if d.get(key) is not None], float)
    y = np.array([d[key] for d in rows if d.get(key) is not None], float)
    return x, y


def fill_end(rows):
    """First iteration index where episode length reaches 90% of its late-run level."""
    _, L = series(rows, LEN)
    if len(L) < 20:
        return 0
    late = np.median(L[len(L) // 2:])
    hit = np.nonzero(L >= 0.9 * late)[0]
    return int(hit[0]) if len(hit) else 0


def trend(x, y):
    """Slope per 100 it and its SE from 10-iteration block means."""
    nb = len(y) // BLOCK
    if nb < 3:
        return math.nan, math.nan
    xb = x[-nb * BLOCK:].reshape(nb, BLOCK).mean(1)
    yb = y[-nb * BLOCK:].reshape(nb, BLOCK).mean(1)
    A = np.vstack([xb - xb.mean(), np.ones(nb)]).T
    coef, res, *_ = np.linalg.lstsq(A, yb, rcond=None)
    dof = max(nb - 2, 1)
    s2 = float(res[0]) / dof if len(res) else float(np.sum((yb - A @ coef) ** 2)) / dof
    se = math.sqrt(s2 / np.sum((xb - xb.mean()) ** 2))
    return coef[0] * 100, se * 100


def verdict(key, level, slope, se):
    if math.isnan(slope):
        return "too short"
    tol = max(REL_TOL * abs(level), ABS_TOL)
    lo, hi = slope - 2 * se, slope + 2 * se
    sign = -1 if LOWER_IS_BETTER.search(key) else 1
    if lo > tol:
        return "RISING" if sign > 0 else "WORSE (rising)"
    if hi < -tol:
        return "FALLING" if sign > 0 else "BETTER (falling)"
    return "FLAT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--window", type=int, default=100, help="iterations at the end of each segment to fit")
    ap.add_argument("--png", help="also save the curve (mean reward + turn error) here")
    a = ap.parse_args()

    segs = []
    for name in a.runs:
        full, state, keys, rows = fetch(name)
        f = fill_end(rows)
        segs.append((full, state, keys, rows, f))
        steps = [d["_step"] for d in rows]
        print(f"\n== {full}  ({state}, it {steps[0]}–{steps[-1]}; start-up ramp ends at it {steps[f]})")
        x, y = series(rows[f:], MAIN)
        print(f"   mean reward: start {series(rows, MAIN)[1][0]:.1f}, after ramp {y[:BLOCK].mean():.1f}, "
              f"best {y.max():.1f} at {int(x[y.argmax()])}, last {BLOCK} it {y[-BLOCK:].mean():.1f}")

    # Verdict on the last segment's tail (the iterations a continuation would extend)
    full, state, keys, rows, f = segs[-1]
    tail = rows[f:][-a.window:]
    print(f"\nTrend over the last {len(tail)} iterations of {full} (per 100 it, ±2 SE, {BLOCK}-it blocks):")
    order = [MAIN, "Metrics/twist/error_vel_yaw", "Metrics/twist/error_vel_xy", LEN]
    order += sorted(k for k in keys if k.startswith("Episode_Reward/"))
    order += sorted(k for k in keys if k.startswith("Episode_Termination/"))
    print(f"  {'curve':<40} {'level':>9} {'change/100it':>18}  verdict")
    for k in order:
        if k not in keys:
            continue
        x, y = series(tail, k)
        if len(y) < 3 * BLOCK:
            continue
        s, se = trend(x, y)
        lvl = y[-BLOCK:].mean()
        print(f"  {k:<40} {lvl:9.3f} {s:+9.3f} ± {2 * se:<6.3f}  {verdict(k, lvl, s, se)}")
    sched = [k for k in keys if k.startswith("Curriculum/")]
    moved = []
    for k in sched:
        _, y = series(tail, k)
        if len(y) and np.ptp(y) > 0:
            moved.append(k)
    if moved:
        print(f"  note: schedules still moving in this window: {', '.join(moved)} — a flat reward can hide a"
              " harder task; judge by the exam.")

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        for full, _, keys, rows, f in segs:
            x, y = series(rows, MAIN)
            ax[0].plot(x, y, lw=1, label=full.split("_", 2)[-1])
            ax[0].axvline(rows[f]["_step"], color="grey", ls=":", lw=0.8)
            if "Metrics/twist/error_vel_yaw" in keys:
                ax[1].plot(*series(rows, "Metrics/twist/error_vel_yaw"), lw=1)
        ax[0].set_ylabel("mean reward"); ax[0].legend(fontsize=7)
        ax[1].set_ylabel("turn error (rad/s)"); ax[1].set_xlabel("iteration")
        fig.tight_layout(); fig.savefig(a.png, dpi=120)
        print(f"\nplot: {a.png}")


if __name__ == "__main__":
    main()
