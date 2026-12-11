#!/usr/bin/env python3
"""Windowed summary of a football training log: logsummary.py <run> [window]"""
import csv, sys
import numpy as np
rows = list(csv.DictReader(open(f"football/runs/{sys.argv[1]}/log.csv")))
W = int(sys.argv[2]) if len(sys.argv) > 2 else 50
f = lambda k, s: np.nanmean([float(r[k]) for r in s]) if k in s[0] else float("nan")
for a in range(0, len(rows), W):
    s = rows[a:a + W]
    print(f"it {a:4d}-{a + len(s) - 1:4d}: ent {f('ent', s):.2f} akl {f('anchor_kl', s):.3f} lr {f('lr', s):.1e} "
          f"self goals/ep {f('self_goals', s):.2f} | vs scripted {f('scr_gf', s):.2f}-{f('scr_ga', s):.2f} "
          f"| vs past {f('past_gf', s):.2f}-{f('past_ga', s):.2f} | falls/ep {f('falls_per_ep', s):.2f}")
