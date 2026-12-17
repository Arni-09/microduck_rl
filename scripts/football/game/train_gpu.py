#!/usr/bin/env python3
"""PPO self-play for the 3v3 football policy on the GPU (football/gpu_env.py).

GPU twin of the bare-agent CPU trainer (football_train.py, not imported): same networks (policy.ActorCritic), same
observations / rewards / kickoffs / scripted opponent, same PPO + centralized
critic + BC anchor + adaptive-lr recipe, same checkpoint format (so the CPU
evaluators load the result). The difference is the rollout: W worlds of full
physics stepped together on one GPU instead of 22 CPU processes.

Opponents, drawn per episode per world:
  self      both teams = the current policy; all 6 players' data is learned from
  past      one team = a frozen snapshot (K slots, refilled from the pool every
            --snapshot-swap iterations); only the learner team's data is used
  scripted  one team = the scripted baseline

Continue a CPU run (weights + optimizer + iteration counter + schedules):
  uv run scripts/football/game/train_gpu.py \
      --run-name gpu-selfplay-from-v4-it950 --init football/runs/v4/model_950.pt \
      --pool-glob 'football/runs/v4/model_*.pt' --resume-schedules-from football/runs/v4

Writes football/runs/<run>/{model_<it>.pt, policy.pt, log.csv, cfg.json}.
"""
import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import csv
import glob
import json
import math
import re
import sys
import time

import numpy as np
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football.env import RewardCfg
from mjlab_microduck.football.gpu_env import GpuEnvCfg, GpuFootballEnv, scripted_team_t
from mjlab_microduck.football.gpu_physics import GpuPhysicsCfg
from mjlab_microduck.football.obs import actor_dim, critic_dim
from mjlab_microduck.football.policy import ActorCritic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_play import add_game_args, game_kw  # noqa: E402


def load_actor(path, dev, npt=F.N_PER_TEAM):
    net = ActorCritic(n_per_team=npt).to(dev)
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["model"])
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=32, help="HL steps per world per iteration")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="default: last lr of --resume-schedules-from, else 1e-4")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatch", type=int, default=32768)
    ap.add_argument("--ent", type=float, default=None)
    ap.add_argument("--ent-final", type=float, default=None)
    ap.add_argument("--p-self", type=float, default=0.4)
    ap.add_argument("--p-past", type=float, default=0.3)
    ap.add_argument("--p-scripted", type=float, default=0.3)
    ap.add_argument("--past-slots", type=int, default=4)
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--snapshot-swap", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--episode-s", type=float, default=60.0)
    ap.add_argument("--random-kickoff-prob", type=float, default=0.5)
    ap.add_argument("--w-goal", type=float, default=10.0)
    ap.add_argument("--w-ball", type=float, default=2.0)
    ap.add_argument("--w-approach", type=float, default=0.5)
    ap.add_argument("--w-fall", type=float, default=1.0)
    ap.add_argument("--init", default=None, help="checkpoint to continue (weights + optimizer + iteration), or omit for scratch")
    ap.add_argument("--pool-glob", default=None, help="extra frozen opponents for the past pool")
    ap.add_argument("--anchor", default=None)
    ap.add_argument("--anchor-beta", type=float, default=None)
    ap.add_argument("--anchor-beta-final", type=float, default=None)
    ap.add_argument("--resume-schedules-from", default=None,
                    help="CPU run dir: continue its anchor/entropy schedules and lr from where --init stopped")
    ap.add_argument("--kl-target", type=float, default=0.005)
    ap.add_argument("--device", default="cuda:0")
    add_game_args(ap)
    a = ap.parse_args()
    gk = game_kw(a)
    NPT = a.n_per_team
    N = 2 * NPT
    ACTOR_DIM, CRITIC_DIM = actor_dim(NPT), critic_dim(NPT)

    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 99)
    run_dir = os.path.join("football", "runs", a.run_name)     # relative to the repo root (run from there)
    os.makedirs(run_dir, exist_ok=True)

    ck = torch.load(a.init, map_location=dev, weights_only=False) if a.init else {}
    start_it = int(ck.get("iter", 0))
    if a.anchor is None and a.init is not None:
        default_bc = "football/runs/bc/model_0.pt"
        if os.path.isfile(default_bc):
            a.anchor = default_bc
    # Schedules: continue the source run's linear schedules at the iteration we resume from.
    if a.resume_schedules_from:
        src = json.load(open(os.path.join(a.resume_schedules_from, "cfg.json")))
        frac = start_it / src["iters"]
        lerp = lambda x0, x1: x0 + (x1 - x0) * frac
        a.ent = a.ent if a.ent is not None else lerp(src["ent"], src["ent_final"])
        a.ent_final = a.ent_final if a.ent_final is not None else src["ent_final"]
        a.anchor_beta = a.anchor_beta if a.anchor_beta is not None else lerp(src["anchor_beta"], src["anchor_beta_final"])
        a.anchor_beta_final = a.anchor_beta_final if a.anchor_beta_final is not None else src["anchor_beta_final"]
        if a.lr is None:
            with open(os.path.join(a.resume_schedules_from, "log.csv")) as f:
                rows = [r for r in csv.DictReader(f) if int(r["iter"]) < start_it]
            a.lr = float(rows[-1]["lr"])
    a.ent = 0.002 if a.ent is None else a.ent
    a.ent_final = 0.001 if a.ent_final is None else a.ent_final
    a.anchor_beta = 0.2 if a.anchor_beta is None else a.anchor_beta
    a.anchor_beta_final = 0.05 if a.anchor_beta_final is None else a.anchor_beta_final
    a.lr = 1e-4 if a.lr is None else a.lr
    with open(os.path.join(run_dir, "cfg.json"), "w") as f:
        json.dump(dict(vars(a), start_iter=start_it), f, indent=1)

    net = ActorCritic(n_per_team=NPT).to(dev)
    if "model" in ck:
        net.load_state_dict(ck["model"])
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    if "opt" in ck:
        opt.load_state_dict(ck["opt"])
    lr = a.lr
    anchor = load_actor(a.anchor, dev, NPT) if a.anchor else None

    # Past-opponent pool: state dicts on CPU; K slot nets on the GPU.
    pool = []
    if a.pool_glob:
        files = sorted(glob.glob(a.pool_glob), key=lambda p: int(re.findall(r"(\d+)", os.path.basename(p))[-1]))
        files = [p for p in files if int(re.findall(r"(\d+)", os.path.basename(p))[-1]) <= start_it]
        for p in files:
            pool.append(torch.load(p, map_location="cpu", weights_only=False)["model"])
    if a.anchor:
        pool.insert(0, torch.load(a.anchor, map_location="cpu", weights_only=False)["model"])
    pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    slots = [ActorCritic(n_per_team=NPT).to(dev) for _ in range(a.past_slots)]
    rng = np.random.default_rng(a.seed)

    def refill_slots():
        # half the slots from the latest quarter of the pool, half uniform (recency + diversity)
        for k, s in enumerate(slots):
            lo = 0 if k % 2 else max(0, len(pool) - max(1, len(pool) // 4))
            s.load_state_dict(pool[int(rng.integers(lo, len(pool)))])
            s.eval()

    refill_slots()
    print(f"[init] {a.init} iter {start_it} | pool {len(pool)} | lr {lr:.2e} ent {a.ent:.4f}->{a.ent_final:.4f} "
          f"anchor beta {a.anchor_beta:.3f}->{a.anchor_beta_final:.3f}", flush=True)

    env = GpuFootballEnv(GpuEnvCfg(
        episode_s=a.episode_s, random_kickoff_prob=a.random_kickoff_prob,
        reward=RewardCfg(goal=a.w_goal, ball=a.w_ball, approach=a.w_approach, fall=a.w_fall), actions=gk["actions"],
        physics=GpuPhysicsCfg(num_worlds=a.worlds, device=str(dev), seed=a.seed, walker=gk["walker"],
                              n_per_team=NPT, pitch=gk["pitch"])))
    W, T = a.worlds, a.horizon
    obs, cobs = env.reset_all()

    probs = torch.tensor([a.p_self, a.p_past, a.p_scripted], device=dev)

    def sample_modes(n):
        return (torch.multinomial(probs.expand(n, -1), 1, generator=gen).squeeze(1),
                torch.randint(0, 2, (n,), generator=gen, device=dev),
                torch.randint(0, a.past_slots, (n,), generator=gen, device=dev))

    mode, learner, slot = sample_modes(W)
    full_ep = torch.zeros(W, dtype=torch.bool, device=dev)     # first (staggered) episodes are partial
    ep_falls = torch.zeros(W, device=dev)
    ep_stats = []        # (mode, learner, goals_team0, goals_team1, falls)

    log_path = os.path.join(run_dir, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    logw = csv.writer(log_f)
    if new_log:
        logw.writerow(["iter", "steps", "fps", "rew", "ent", "vloss", "pg", "kl", "ep_done", "self_goals",
                       "past_gf", "past_ga", "scr_gf", "scr_ga", "scr_n", "past_n", "falls_per_ep", "anchor_kl",
                       "lr", "collect_s", "update_s"])
    total_steps = 0
    t_start = time.time()
    team_of = torch.tensor([0] * NPT + [1] * NPT, device=dev)
    ar6 = torch.arange(N, device=dev)

    B_obs = torch.zeros(T, W, N, ACTOR_DIM, device=dev)
    B_cobs = torch.zeros(T, W, N, CRITIC_DIM, device=dev)
    B_act = torch.zeros(T, W, N, dtype=torch.long, device=dev)
    B_logp = torch.zeros(T, W, N, device=dev)
    B_rew = torch.zeros(T, W, N, device=dev)
    B_done = torch.zeros(T, W, device=dev)
    B_fval = torch.zeros(T, W, N, device=dev)
    B_mask = torch.zeros(T, W, N, device=dev)

    for it in range(start_it, start_it + a.iters):
        frac = (it - start_it) / max(1, a.iters)
        ent_coef = a.ent + (a.ent_final - a.ent) * frac
        beta = a.anchor_beta + (a.anchor_beta_final - a.anchor_beta) * frac
        if (it - start_it) % a.snapshot_swap == 0:
            refill_slots()
        t0 = time.time()
        net.eval()
        nan_it = 0
        with torch.no_grad():
            for t in range(T):
                dist = torch.distributions.Categorical(logits=net.actor(obs))
                act = dist.sample()
                logp = dist.log_prob(act)
                # opponents: the non-learner team of past / scripted worlds
                opp_team_mask = (team_of[None] != learner[:, None]) & (mode[:, None] != 0)      # (W,6)
                if (mode == 1).any():
                    for k, s in enumerate(slots):
                        wk = (mode == 1) & (slot == k)
                        if wk.any():
                            ak = torch.distributions.Categorical(logits=s.actor(obs[wk])).sample()
                            act[wk] = torch.where(opp_team_mask[wk], ak, act[wk])
                if (mode == 2).any():
                    st = env.state()
                    sa = torch.cat([scripted_team_t(st, 0, env.pitch), scripted_team_t(st, 1, env.pitch)], 1)
                    ws = (mode == 2)[:, None] & opp_team_mask
                    act = torch.where(ws, sa, act)
                B_obs[t], B_cobs[t], B_act[t], B_logp[t] = obs, cobs, act, logp
                B_mask[t] = (~opp_team_mask).float()
                obs, cobs, r, done, info = env.step(act)
                B_rew[t] = r
                ep_falls += info["falls_team"].sum(1).float()
                nan_it += int(info["nan_worlds"].sum())
                full_ep = full_ep & ~info["nan_worlds"]   # a blown-up episode is not a played match
                B_done[t] = done.float()
                if done.any():
                    B_fval[t] = torch.where(done[:, None], net.value(cobs), 0.0)
                    ids = torch.nonzero(done).squeeze(1)
                    sc = env.score[ids]
                    for w_i, m_i, l_i, g0, g1, fa, fu in zip(ids.tolist(), mode[ids].tolist(), learner[ids].tolist(),
                                                             sc[:, 0].tolist(), sc[:, 1].tolist(),
                                                             ep_falls[ids].tolist(), full_ep[ids].tolist()):
                        if fu:
                            ep_stats.append((m_i, l_i, g0, g1, fa))
                    env.reset_worlds(ids)
                    full_ep[ids] = True
                    ep_falls[ids] = 0
                    m2, l2, s2 = sample_modes(len(ids))
                    mode[ids], learner[ids], slot[ids] = m2, l2, s2
                    obs, cobs = env.observe()
            last_v = net.value(cobs)
            B_val = net.value(B_cobs)
        collect_s = time.time() - t0
        total_steps += T * W

        # GAE; episodes end only by the time limit -> bootstrap from the final state's value.
        t1 = time.time()
        adv = torch.zeros(T, W, N, device=dev)
        gae = torch.zeros(W, N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else B_val[t + 1]
            d = B_done[t][:, None]
            nv = d * B_fval[t] + (1 - d) * nv
            delta = B_rew[t] + a.gamma * nv - B_val[t]
            gae = delta + a.gamma * a.lam * (1 - d) * gae
            adv[t] = gae
        ret = adv + B_val
        sel = B_mask.reshape(-1) > 0
        f_obs, f_cobs = B_obs.reshape(-1, ACTOR_DIM)[sel], B_cobs.reshape(-1, CRITIC_DIM)[sel]
        f_act, f_logp = B_act.reshape(-1)[sel], B_logp.reshape(-1)[sel]
        f_adv, f_ret, f_val = adv.reshape(-1)[sel], ret.reshape(-1)[sel], B_val.reshape(-1)[sel]
        n_s = f_obs.shape[0]
        stats = dict(ent=0.0, vloss=0.0, pg=0.0, kl=0.0, anchor_kl=0.0)
        for g in opt.param_groups:
            g["lr"] = lr
        net.train()
        n_upd = 0
        for _ in range(a.epochs):
            perm = torch.randperm(n_s, device=dev)
            for s0 in range(0, n_s, a.minibatch):
                idx = perm[s0:s0 + a.minibatch]
                dist = net.dist(f_obs[idx])
                logp = dist.log_prob(f_act[idx])
                ratio = torch.exp(logp - f_logp[idx])
                ad = f_adv[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = -torch.min(ratio * ad, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * ad).mean()
                v = net.value(f_cobs[idx])
                v_clip = f_val[idx] + torch.clamp(v - f_val[idx], -a.clip * 5, a.clip * 5)
                vloss = 0.5 * torch.max((v - f_ret[idx]) ** 2, (v_clip - f_ret[idx]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg - ent_coef * ent + 0.5 * vloss
                if anchor is not None:
                    with torch.no_grad():
                        lp_anchor = torch.log_softmax(anchor.actor(f_obs[idx]), -1)
                    lp = torch.log_softmax(dist.logits, -1)
                    akl = (lp_anchor.exp() * (lp_anchor - lp)).sum(-1).mean()
                    loss = loss + beta * akl
                    stats["anchor_kl"] += akl.item()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    stats["kl"] += ((ratio - 1) - torch.log(ratio)).mean().item()
                stats["ent"] += ent.item(); stats["vloss"] += vloss.item(); stats["pg"] += pg.item()
                n_upd += 1
        for k in stats:
            stats[k] /= max(1, n_upd)
        if a.kl_target > 0:
            if stats["kl"] > 2.0 * a.kl_target:
                lr = max(lr / 1.5, 1e-5)
            elif stats["kl"] < 0.5 * a.kl_target:
                lr = min(lr * 1.5, 1e-3)
        update_s = time.time() - t1

        recent = ep_stats[-1000:]

        def gf_ga(m):
            xs = [e for e in recent if e[0] == m]
            if not xs:
                return float("nan"), float("nan"), 0
            gf = np.mean([e[2] if e[1] == 0 else e[3] for e in xs])
            ga = np.mean([e[3] if e[1] == 0 else e[2] for e in xs])
            return gf, ga, len(xs)

        self_eps = [e for e in recent if e[0] == 0]
        self_goals = np.mean([e[2] + e[3] for e in self_eps]) if self_eps else float("nan")
        pgf, pga, pn = gf_ga(1)
        sgf, sga, sn = gf_ga(2)
        falls = np.mean([e[4] for e in recent]) if recent else float("nan")
        fps = T * W * N / (time.time() - t0)
        mrew = float(B_rew[B_mask > 0].mean())
        logw.writerow([it, total_steps, round(fps), mrew, stats["ent"], stats["vloss"], stats["pg"], stats["kl"],
                       len(ep_stats), self_goals, pgf, pga, sgf, sga, sn, pn, falls, stats["anchor_kl"], lr,
                       round(collect_s, 1), round(update_s, 1)])
        log_f.flush()
        el = time.time() - t_start
        print(f"it {it:5d} | {fps:6.0f} sps (collect {collect_s:.0f}s upd {update_s:.0f}s, {n_s} samples) | "
              f"rew {mrew:+.4f} ent {stats['ent']:.2f} vl {stats['vloss']:.3f} kl {stats['kl']:.4f} "
              f"akl {stats['anchor_kl']:.3f} lr {lr:.1e} | eps {len(ep_stats)} self goals/ep {self_goals:.2f} | "
              f"vs past {pgf:.2f}-{pga:.2f} (n={pn}) | vs scripted {sgf:.2f}-{sga:.2f} (n={sn}) | "
              f"falls/ep {falls:.2f} | nan-reset worlds {nan_it} | {el / 60:.0f} min", flush=True)
        if (it + 1 - start_it) % a.snapshot_every == 0:
            pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        if (it + 1) % a.save_every == 0 or it == start_it + a.iters - 1:
            ckp = dict(model=net.state_dict(), opt=opt.state_dict(), iter=it + 1, hidden=(256, 256),
                       args=vars(a), lr=lr, n_per_team=NPT, walker=a.walker)
            torch.save(ckp, os.path.join(run_dir, f"model_{it + 1}.pt"))
            torch.save(ckp, os.path.join(run_dir, "policy.pt"))


if __name__ == "__main__":
    main()
