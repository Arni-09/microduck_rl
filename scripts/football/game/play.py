#!/usr/bin/env python3
"""Play full-physics 3v3 matches between two team controllers; optionally record video.

Controllers: `scripted`, `stand`, `random`, a policy checkpoint path (greedy
actions), or `sample:<path>` (sampled actions).

  # one recorded match
  MUJOCO_GL=egl uv run scripts/football/game/play.py --blue football/runs/<run>/policy.pt --red scripted \
      --matches 1 --duration 60 --video football/media/match.mp4
  # tournament statistics (parallel, no video)
  uv run scripts/football/game/play.py --blue <pt> --red scripted --matches 40 --duration 120 --procs 20 \
      --json football/eval/pt_vs_scripted.json

Each match is played twice per seed with sides swapped (blue team = team 0
attacks +x first, then the controllers swap sides), so field asymmetries cancel.
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np


def play_match(blue, red, seed, duration, swap=False, video=None, view="broadcast", random_kickoff=0.0):
    from mjlab_microduck.football import field as F
    from mjlab_microduck.football.env import EnvCfg, FootballEnv
    from mjlab_microduck.football.physics import PhysicsCfg
    from mjlab_microduck.football.policy import make_controller

    cb, cr = make_controller(blue, seed), make_controller(red, seed + 1)
    teams = (cr, cb) if swap else (cb, cr)
    env = FootballEnv(EnvCfg(physics=PhysicsCfg(seed=seed), episode_s=duration,
                             random_kickoff_prob=random_kickoff))
    obs, _ = env.reset()
    n = env.npt
    frames, renderer = [], None
    if video:
        from mjlab_microduck.football.render import MatchRenderer
        renderer = MatchRenderer(env.phys, view=view)
    falls = np.zeros(2)
    touches = np.zeros(2)
    poss_time = np.zeros(2)
    ball_x_sum = 0.0
    events = []
    k = 0
    ll_count = [0]
    while True:
        st = env.state()
        acts = np.concatenate([teams[0].act(st, obs[:n], 0), teams[1].act(st, obs[n:], 1)])
        # Possession proxy: the team with the player closest to the ball (< 0.25 m).
        d = np.linalg.norm(st["pos"] - st["ball_pos"], axis=1)
        j = int(np.argmin(d))
        if d[j] < 0.25:
            poss_time[j // n] += 1
        ball_x_sum += st["ball_pos"][0]
        if renderer is not None:
            def cb_frame(phys):
                ll_count[0] += 1
                if ll_count[0] % 2 == 0:   # 25 fps from the 50 Hz low-level loop
                    sc = env.score[::-1] if swap else env.score
                    frames.append(renderer.frame(text=f"t={env.t * F.HL_DT:5.1f}s   blue {sc[0]} - {sc[1]} red   "
                                                      f"[blue: {blue}] [red: {red}]"))
            obs, _, _, done, info = env.step(acts, callback=cb_frame)
        else:
            obs, _, _, done, info = env.step(acts)
        falls += np.array([info.get("falls_team", (0, 0))[0], info.get("falls_team", (0, 0))[1]])
        if info["goal"]:
            events.append((round(env.t * F.HL_DT, 1), "team0" if info["goal"] > 0 else "team1"))
        k += 1
        if done:
            break
    score = env.score.copy()
    if swap:
        score = score[::-1]
        falls = falls[::-1]
        poss_time = poss_time[::-1]
        ball_x_sum = -ball_x_sum
    res = dict(seed=seed, swap=swap, blue=blue, red=red, blue_goals=int(score[0]), red_goals=int(score[1]),
               blue_falls=int(falls[0]), red_falls=int(falls[1]),
               blue_possession=float(poss_time[0] / k), red_possession=float(poss_time[1] / k),
               mean_ball_x_blue_attack=float(ball_x_sum / k), events=events)
    if video:
        from mjlab_microduck.football.render import save_video
        save_video(frames, video, fps=25)
    return res


def _job(a):
    return play_match(*a)


def summarize(results):
    bg = np.array([r["blue_goals"] for r in results])
    rg = np.array([r["red_goals"] for r in results])
    w = (bg > rg).mean(); dr = (bg == rg).mean(); l = (bg < rg).mean()
    return dict(matches=len(results), blue_win=float(w), draw=float(dr), blue_loss=float(l),
                blue_goals_per_match=float(bg.mean()), red_goals_per_match=float(rg.mean()),
                goal_diff_per_match=float((bg - rg).mean()),
                goal_diff_sem=float((bg - rg).std(ddof=1) / np.sqrt(len(bg))) if len(bg) > 1 else 0.0,
                blue_falls_per_match=float(np.mean([r["blue_falls"] for r in results])),
                red_falls_per_match=float(np.mean([r["red_falls"] for r in results])),
                blue_possession=float(np.mean([r["blue_possession"] for r in results])),
                red_possession=float(np.mean([r["red_possession"] for r in results])),
                mean_ball_x_blue_attack=float(np.mean([r["mean_ball_x_blue_attack"] for r in results])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", required=True)
    ap.add_argument("--red", required=True)
    ap.add_argument("--matches", type=int, default=1, help="number of seeds; each seed is played on both sides")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--video", default=None, help="record the first match (no side swap) to this mp4")
    ap.add_argument("--view", default="broadcast", choices=("broadcast", "top"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-swap", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.video:
        r = play_match(a.blue, a.red, a.seed, a.duration, False, a.video, a.view)
        print(json.dumps(r))
    else:
        jobs = []
        for s in range(a.matches):
            for swap in ((False,) if a.no_swap else (False, True)):
                jobs.append((a.blue, a.red, a.seed + s, a.duration, swap))
        with mp.Pool(min(a.procs, len(jobs))) as pool:
            results = pool.map(_job, jobs)
        summ = summarize(results)
        print(json.dumps(summ, indent=1))
        print(f"{len(jobs)} matches x {a.duration:.0f}s in {time.time() - t0:.0f}s")
        if a.json:
            os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
            with open(a.json, "w") as f:
                json.dump(dict(args=vars(a), summary=summ, matches=results), f, indent=1)
