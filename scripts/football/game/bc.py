#!/usr/bin/env python3
"""Behaviour-cloning warm start for the football policy (+ DAgger rounds).

Round 0 plays scripted-vs-scripted and scripted-vs-random matches in full
physics and records (actor obs, scripted action) for every scripted player.
Each DAgger round then lets the current clone drive ALL players (sampled
actions) while the scripted team logic labels what it would have done, so the
clone also learns to recover from the states its own mistakes lead to.

  uv run scripts/football/game/bc.py --out football/runs/bc --games 220 --dagger 2

Writes <out>/model_0.pt (actor = clone, critic untrained) for
the CPU trainer of the bare-agent run (not imported; train_gpu.py --init continues it).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import time

import numpy as np

from mjlab_microduck.football import field as F

N = 2 * F.N_PER_TEAM
NPT = F.N_PER_TEAM


def _collect(args):
    seed, mode, actor_sd, episode_s = args
    import sys
    from mjlab_microduck.football.policy import NumpyActor
    from mjlab_microduck.football import scripted
    from mjlab_microduck.football.env import EnvCfg, FootballEnv
    from mjlab_microduck.football.physics import PhysicsCfg

    rng = np.random.default_rng(seed)
    env = FootballEnv(EnvCfg(physics=PhysicsCfg(seed=seed), episode_s=episode_s, random_kickoff_prob=0.5))
    obs, _ = env.reset()
    actor = NumpyActor(actor_sd) if actor_sd is not None else None
    X, Y = [], []
    rand_team = int(rng.integers(0, 2))
    held = rng.integers(0, F.N_ACTIONS, NPT)
    done = False
    while not done:
        st = env.state()
        expert = scripted.all_actions(st, NPT)
        if mode == "scripted":
            act, label = expert, np.ones(N, bool)
        elif mode == "vs_random":
            act = expert.copy()
            if rng.random() < 0.1:
                held = rng.integers(0, F.N_ACTIONS, NPT)
            act[rand_team * NPT:(rand_team + 1) * NPT] = held
            label = np.ones(N, bool)
            label[rand_team * NPT:(rand_team + 1) * NPT] = False
        else:   # dagger: the clone drives everyone, the expert labels everyone
            act, _ = actor.sample(obs, rng)
            label = np.ones(N, bool)
        X.append(obs[label])
        Y.append(expert[label])
        obs, _, _, done, _ = env.step(act)
    return np.concatenate(X), np.concatenate(Y)


def collect(games, mode, actor_sd, seed0, procs, episode_s):
    jobs = [(seed0 + g, mode, actor_sd, episode_s) for g in range(games)]
    with mp.get_context("spawn").Pool(procs) as pool:
        res = pool.map(_collect, jobs)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def train_bc(net, X, Y, dev, epochs, lr=1e-3, batch=4096):
    import torch
    opt = torch.optim.Adam(net.actor.parameters(), lr=lr)
    Xt = torch.as_tensor(X, device=dev)
    Yt = torch.as_tensor(Y, device=dev)
    n = len(Xt)
    perm0 = torch.randperm(n, device=dev)
    val, tr = perm0[: n // 20], perm0[n // 20:]
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            loss = torch.nn.functional.cross_entropy(net.actor(Xt[idx]), Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 10 == 0 or ep == epochs - 1:
            with torch.no_grad():
                acc = (net.actor(Xt[val]).argmax(-1) == Yt[val]).float().mean().item()
            print(f"  epoch {ep:3d} train CE {tot / len(tr):.3f}  val acc {acc:.3f}", flush=True)
    return acc


def main():
    import torch
    from mjlab_microduck.football.policy import ActorCritic

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=220, help="games per collection round")
    ap.add_argument("--dagger", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--procs", type=int, default=22)
    ap.add_argument("--episode-s", type=float, default=60.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = ActorCritic().to(dev)

    t0 = time.time()
    X1, Y1 = collect(a.games, "scripted", None, 0, a.procs, a.episode_s)
    X2, Y2 = collect(a.games // 2, "vs_random", None, 10_000, a.procs, a.episode_s)
    X, Y = np.concatenate([X1, X2]), np.concatenate([Y1, Y2])
    print(f"round 0: {len(X)} samples ({time.time() - t0:.0f}s); action histogram "
          f"{np.bincount(Y, minlength=F.N_ACTIONS)}", flush=True)
    acc = train_bc(net, X, Y, dev, a.epochs)
    for r in range(a.dagger):
        sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items() if k.startswith("actor.")}
        Xd, Yd = collect(a.games, "dagger", sd, 20_000 + 1000 * r, a.procs, a.episode_s)
        X, Y = np.concatenate([X, Xd]), np.concatenate([Y, Yd])
        print(f"dagger round {r + 1}: +{len(Xd)} samples, total {len(X)} ({time.time() - t0:.0f}s)", flush=True)
        acc = train_bc(net, X, Y, dev, a.epochs)
    np.savez_compressed(os.path.join(a.out, "bc_data.npz"), X=X, Y=Y)
    ck = dict(model=net.state_dict(), iter=0, hidden=(256, 256), bc_val_acc=acc)
    torch.save(ck, os.path.join(a.out, "model_0.pt"))
    torch.save(ck, os.path.join(a.out, "policy.pt"))
    print(f"saved {a.out}/model_0.pt  (val acc {acc:.3f}, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
