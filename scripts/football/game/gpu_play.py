#!/usr/bin/env python3
"""GPU tournament: many full-physics 3v3 matches at once (football/gpu_env.py).

Same controllers and statistics as scripts/football/game/play.py (the CPU evaluator):
`scripted`, `stand`, `random`, a checkpoint path (greedy) or `sample:<path>`.
Formation kickoffs, half of the matches with sides swapped.

  uv run scripts/football/game/gpu_play.py \
      --blue football/runs/<run>/policy.pt --red scripted --matches 512 --duration 120 \
      --json football/eval/gpu/<tag>.json
"""
import argparse
import json
import time

import numpy as np
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football.gpu_env import GpuEnvCfg, GpuFootballEnv, NPT, scripted_team_t
from mjlab_microduck.football.gpu_physics import GpuPhysicsCfg


class Ctl:
    """spec -> callable(state, obs_team (W,3,D), team) -> (W,3) long actions."""

    def __init__(self, spec, W, device, seed):
        self.spec, self.W, self.dev = spec, W, device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.cur = None
        self.net = None
        if spec not in ("scripted", "stand", "random"):
            from mjlab_microduck.football.policy import ActorCritic
            path = spec.split(":", 1)[1] if spec.startswith("sample:") else spec
            ck = torch.load(path, map_location=device, weights_only=False)
            self.net = ActorCritic(tuple(ck.get("hidden", (256, 256)))).to(device)
            self.net.load_state_dict(ck["model"])
            self.net.eval()
            self.greedy = not spec.startswith("sample:")

    @torch.no_grad()
    def __call__(self, st, obs, team):
        if self.spec == "scripted":
            return scripted_team_t(st, team)
        if self.spec == "stand":
            return torch.zeros(self.W, NPT, dtype=torch.long, device=self.dev)
        if self.spec == "random":   # football.policy.RandomCtl: hold a random primitive, switch w.p. 0.1
            new = torch.randint(0, F.N_ACTIONS, (self.W, NPT), generator=self.gen, device=self.dev)
            if self.cur is None:
                self.cur = new
            sw = torch.rand(self.W, 1, generator=self.gen, device=self.dev) < 0.1
            self.cur = torch.where(sw, new, self.cur)
            return self.cur
        logits = self.net.actor(obs)
        if self.greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()


def play(blue, red, matches, duration, seed=0, device="cuda:0", env=None):
    """Returns (summary dict, per-match list). Worlds [0, matches/2) have blue = team 0,
    the rest blue = team 1 (sides swapped)."""
    W = matches
    if env is None:
        env = GpuFootballEnv(GpuEnvCfg(episode_s=duration, random_kickoff_prob=0.0, stagger=False,
                                       physics=GpuPhysicsCfg(num_worlds=W, device=device, seed=seed)))
    obs, _ = env.reset_all()
    env.t.zero_()
    cb, cr = Ctl(blue, W, device, seed + 1), Ctl(red, W, device, seed + 2)
    swap = torch.arange(W, device=device) >= W // 2
    dev = device
    falls = torch.zeros(W, 2, device=dev)
    poss = torch.zeros(W, 2, device=dev)
    ball_x = torch.zeros(W, device=dev)
    steps = int(round(duration / F.HL_DT))
    for _ in range(steps):
        st = env.state()
        a_b0, a_r0 = cb(st, obs[:, :NPT], 0), cr(st, obs[:, :NPT], 0)       # controller playing team 0
        a_b1, a_r1 = cb(st, obs[:, NPT:], 1), cr(st, obs[:, NPT:], 1)       # ... team 1
        t0 = torch.where(swap[:, None], a_r0, a_b0)
        t1 = torch.where(swap[:, None], a_b1, a_r1)
        d = torch.linalg.norm(st["pos"] - st["ball_pos"][:, None], dim=-1)
        j = d.argmin(1)
        close = d.gather(1, j[:, None]).squeeze(1) < 0.25
        poss[torch.arange(W, device=dev), j // NPT] += close.float()
        ball_x += st["ball_pos"][:, 0]
        obs, _, _, done, info = env.step(torch.cat([t0, t1], 1))
        falls += info["falls_team"].float()
    score = env.score.float()
    # map team columns to blue/red
    sw = swap[:, None]
    blue_g = torch.where(swap, score[:, 1], score[:, 0])
    red_g = torch.where(swap, score[:, 0], score[:, 1])
    blue_f = torch.where(swap, falls[:, 1], falls[:, 0])
    red_f = torch.where(swap, falls[:, 0], falls[:, 1])
    blue_p = torch.where(swap, poss[:, 1], poss[:, 0]) / steps
    red_p = torch.where(swap, poss[:, 0], poss[:, 1]) / steps
    bx = torch.where(swap, -ball_x, ball_x) / steps          # >0: ball in red's half on average
    diff = (blue_g - red_g).cpu().numpy()
    s = dict(matches=W, duration=duration,
             blue_win=float((blue_g > red_g).float().mean()), draw=float((blue_g == red_g).float().mean()),
             blue_loss=float((blue_g < red_g).float().mean()),
             blue_goals_per_match=float(blue_g.mean()), red_goals_per_match=float(red_g.mean()),
             goal_diff_per_match=float(diff.mean()), goal_diff_sem=float(diff.std(ddof=1) / np.sqrt(W)),
             blue_falls_per_match=float(blue_f.mean()), red_falls_per_match=float(red_f.mean()),
             blue_possession=float(blue_p.mean()), red_possession=float(red_p.mean()),
             mean_ball_x_blue_attack=float(bx.mean()))
    per = [dict(blue_goals=int(b), red_goals=int(r), swapped=bool(w)) for b, r, w in
           zip(blue_g.tolist(), red_g.tolist(), swap.tolist())]
    return s, per


def fmt(tag, s):
    return (f"{tag:34s} win {s['blue_win']:.2f} draw {s['draw']:.2f} loss {s['blue_loss']:.2f} | goals "
            f"{s['blue_goals_per_match']:.2f}-{s['red_goals_per_match']:.2f} | diff {s['goal_diff_per_match']:+.2f} "
            f"+- {s['goal_diff_sem']:.2f} | ball_x {s['mean_ball_x_blue_attack']:+.2f} | falls "
            f"{s['blue_falls_per_match']:.2f}-{s['red_falls_per_match']:.2f} | n={s['matches']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", required=True)
    ap.add_argument("--red", required=True)
    ap.add_argument("--matches", type=int, default=512)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    s, per = play(a.blue, a.red, a.matches, a.duration, a.seed)
    s["wall_s"] = time.time() - t0
    print(fmt(f"{a.blue} vs {a.red}", s), f"| {s['wall_s']:.0f} s")
    if a.json:
        import os
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(dict(summary=s, args=vars(a), matches=per), open(a.json, "w"), indent=1)
