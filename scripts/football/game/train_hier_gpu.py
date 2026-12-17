#!/usr/bin/env python3
"""SMDP PPO self-play for the learned skill selector (football/selector.py) on the GPU game.

train_gpu.py with the option layer (football/options.py) between the policy and the walker:
every HL step (0.2 s) the selector picks one of 15 options (12 walk twists, DRIBBLE to goal,
KICK at goal, PASS = KICK to the best-placed teammate) for each robot whose option is free.

SMDP accounting (football/smdp.py, tests/test_football_selector.py):
  * a robot gets a decision only when its option is not committed (settle / kick / recover) and
    the get-up policy is not running it (selector.decision_mask); only decisions are samples
    (obs, action, log-prob); committed ticks have no sample and no gradient;
  * rewards between two decisions of the same robot are summed with gamma^i (gamma per 0.2 s
    tick), GAE runs over each robot's own chain of decisions with gamma^k / (gamma lam)^k;
  * episode time-out mid-option: bootstrap with V(final state); a decision still open at the
    rollout end: bootstrap gamma^k V(state now) (truncated GAE); a NaN-reset world (gpu_env
    guard) drops its open decisions from the batch and its episode from the stats.
  * opponents (frozen past selectors, the scripted hierarchical team) give no samples.

Opponents, drawn per episode per world: self (both teams learn) / past (a frozen snapshot) /
scripted = the scripted hierarchical team (--opp-scripted, default hier-dribble, its walk twist
as in gpu_play so it plays exactly the tournament's hier-dribble).

  uv run scripts/football/game/train_hier_gpu.py --run-name <run> --init football/runs/<bc>/model_0.pt

Writes football/runs/<run>/{model_<it>.pt, policy.pt, log.csv, cfg.json}; checkpoints carry
selector=True (gpu_play.py --blue <ckpt> runs them on the option layer).
"""
import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import csv
import glob
import json
import re
import sys
import time

import numpy as np
import torch

from mjlab_microduck.football import options as O
from mjlab_microduck.football import selector as S
from mjlab_microduck.football.env import RewardCfg
from mjlab_microduck.football.gpu_env import GpuEnvCfg, GpuFootballEnv
from mjlab_microduck.football.gpu_physics import GpuPhysicsCfg
from mjlab_microduck.football.hier_team import hier_cfg, hier_team_t
from mjlab_microduck.football.smdp import smdp_gae

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_play import add_game_args, game_kw  # noqa: E402


def hier_selector_actions(st, pitch, layer, cfg):
    """The scripted hierarchical team on both sides: selector actions (W, N) + its walk twists (W, N)."""
    a, w = [], []
    for team in (0, 1):
        acts, opts, tg = hier_team_t(st, team, pitch, layer, cfg)
        a.append(S.hier_to_selector(acts, opts, tg, team, pitch))
        w.append(acts)
    return torch.cat(a, 1), torch.cat(w, 1)


def anchor_beta_at(k, beta, beta_final, iters):
    """KL-anchor weight at the k-th iteration of this run (k = it - start_it): constant `beta`, or linear from
    `beta` (k = 0) to `beta_final` (k = iters) when beta_final is given."""
    if beta_final is None or iters <= 0:
        return beta
    f = min(max(k / iters, 0.0), 1.0)
    return beta + (beta_final - beta) * f


def anchor_kl(logits, lp_anchor, mode="reverse"):
    """Mean KL divergence between the policy (`logits`) and the anchor (`lp_anchor` log-probs).
    `forward` = KL(anchor || policy); `reverse` = KL(policy || anchor)."""
    lp = torch.log_softmax(logits, -1)
    if mode == "forward":
        return (lp_anchor.exp() * (lp_anchor - lp)).sum(-1).mean()
    if mode == "reverse":
        return (lp.exp() * (lp - lp_anchor)).sum(-1).mean()
    raise ValueError(f"unknown anchor_kl mode: {mode!r}")


def add_anchor(loss, akl, beta, warm):
    """PPO loss + beta * anchor KL. beta <= 0 (or critic warm-up) leaves the loss untouched: the anchor KL is
    then a logged statistic only and never enters the graph."""
    if warm or beta <= 0:
        return loss
    return loss + beta * akl


def should_stop_plateau(scr_gds, past_gds, k, min_iters, window, patience, delta, past_delta):
    """Return True if self-play has plateaued after `k` completed iterations (1-based).
    Requires `patience` consecutive `window`-iter gains of mean(scr_gd) < `delta` AND
    mean(past_gd[-window:]) < `past_delta` (ignoring NaNs)."""
    if patience <= 0 or k < min_iters or len(scr_gds) < (patience + 1) * window:
        return False

    def _wmean(xs):
        arr = [v for v in xs if not np.isnan(v)]
        return float(np.mean(arr)) if arr else float("nan")

    pm = _wmean(past_gds[-window:])
    if np.isnan(pm) or pm >= past_delta:
        return False
    means = [_wmean(scr_gds[len(scr_gds) - (patience + 1 - i) * window: len(scr_gds) - (patience - i) * window])
             for i in range(patience + 1)]
    if any(np.isnan(m) for m in means):
        return False
    return all((means[i + 1] - means[i]) < delta for i in range(patience))


def make_ckpt(net, opt, it, a, lr, npt):
    return dict(model=net.state_dict(), opt=opt.state_dict() if opt is not None else None, iter=it,
                hidden=(256, 256), args=vars(a), lr=lr, n_per_team=npt, walker=a.walker, selector=True,
                n_options=S.N_OPTIONS, actor_dim=S.sel_actor_dim(npt), critic_dim=S.sel_critic_dim(npt),
                kick_mode=getattr(a, "kick_mode", None) or "lineup", pitch=list(getattr(a, "pitch", [])),
                action_mask=bool(getattr(a, "action_mask", False)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=32, help="HL steps (ticks) per world per iteration")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99, help="per 0.2 s tick")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatch", type=int, default=32768)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--p-self", type=float, default=0.4)
    ap.add_argument("--p-past", type=float, default=0.3)
    ap.add_argument("--p-scripted", type=float, default=0.3)
    ap.add_argument("--opp-scripted", default="hier-dribble", help="scripted hierarchical opponent (hier_team.py spec)")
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
    ap.add_argument("--init", default=None, help="selector checkpoint: a BC net (iter 0), a run to resume, or omit for scratch")
    ap.add_argument("--pool-glob", default=None, help="extra frozen selector opponents for the past pool")
    ap.add_argument("--anchor", default=None, help="BC selector for the KL anchor (default: --init if it is iter 0)")
    ap.add_argument("--anchor-beta", type=float, default=0.05)
    ap.add_argument("--anchor-beta-final", type=float, default=None,
                    help="decay the anchor weight linearly from --anchor-beta to this over --iters (default: constant)")
    ap.add_argument("--anchor-kl-mode", choices=["forward", "reverse"], default="reverse",
                    help="KL(policy || anchor) (reverse, default) or KL(anchor || policy) (forward)")
    ap.add_argument("--critic-warmup", type=int, default=0, help="first N iterations update the critic only")
    ap.add_argument("--kl-target", type=float, default=0.005)
    ap.add_argument("--kick-mode", choices=["lineup", "reach"], default=None,
                    help="option-layer KICK (default: the init checkpoint's, else reach if --opp-scripted needs it)")
    ap.add_argument("--lineup-commit-s", type=float, default=0.0,
                    help="keep LINEUP committed for this many seconds before allowing cancellation")
    ap.add_argument("--action-mask", action="store_true",
                    help="mask out-of-range DRIBBLE/KICK/PASS options (and PASS with no upright teammate)")
    ap.add_argument("--plateau-patience", type=int, default=0,
                    help=">0: auto-stop after this many stagnant windows (scr_gd AND past_gd)")
    ap.add_argument("--plateau-min-iters", type=int, default=200)
    ap.add_argument("--plateau-window", type=int, default=50)
    ap.add_argument("--plateau-delta", type=float, default=0.03)
    ap.add_argument("--plateau-past-delta", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=0, help="save + start a background eval every N iterations")
    ap.add_argument("--eval-cmd", default=None, help="shell command run (background) with {ckpt} after each eval save")
    ap.add_argument("--device", default="cuda:0")
    add_game_args(ap)
    ap.set_defaults(walker="avgvx-guard")
    a = ap.parse_args()
    gk = game_kw(a)
    NPT = a.n_per_team
    N = 2 * NPT
    AD, CD = S.sel_actor_dim(NPT), S.sel_critic_dim(NPT)

    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 99)
    run_dir = os.path.join("football", "runs", a.run_name)
    os.makedirs(run_dir, exist_ok=True)

    ck = None
    start_it = 0
    if a.init is not None:
        ck = torch.load(a.init, map_location=dev, weights_only=False)
        assert ck.get("selector"), f"{a.init} is not a selector checkpoint"
        start_it = int(ck.get("iter", 0))
        if a.anchor is None and start_it == 0:
            a.anchor = a.init
    if a.kick_mode is None:
        from mjlab_microduck.football.hier_team import needs_reach_kick
        a.kick_mode = (ck.get("kick_mode") if ck is not None else None) or (
            "reach" if needs_reach_kick(a.opp_scripted) else "lineup")
    with open(os.path.join(run_dir, "cfg.json"), "w") as f:
        json.dump(dict(vars(a), start_iter=start_it), f, indent=1)

    net = S.SelectorAC(n_per_team=NPT).to(dev)
    if ck is not None:
        net.load_state_dict(ck["model"])
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    if ck is not None and ck.get("opt"):
        opt.load_state_dict(ck["opt"])
    lr = a.lr
    lr_cli = "--lr" in sys.argv or any(x.startswith("--lr=") for x in sys.argv)
    if start_it > 0 and ck is not None and "lr" in ck and not lr_cli:
        lr = float(ck["lr"])
        print(f"[resume] restored lr {lr:.1e} from checkpoint", flush=True)
    if a.anchor is None and a.anchor_beta > 0:
        print(f"[warn] --anchor-beta={a.anchor_beta} set with no --anchor; KL anchor is disabled", flush=True)
    anchor = S.load_selector(a.anchor, dev)[0] if a.anchor else None

    pool = []
    if a.pool_glob:
        files = sorted(glob.glob(a.pool_glob), key=lambda p: int(re.findall(r"(\d+)", os.path.basename(p))[-1]))
        pool += [torch.load(p, map_location="cpu", weights_only=False)["model"] for p in files]
    if a.anchor:
        pool.insert(0, torch.load(a.anchor, map_location="cpu", weights_only=False)["model"])
    pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    slots = [S.SelectorAC(n_per_team=NPT).to(dev) for _ in range(a.past_slots)]
    rng = np.random.default_rng(a.seed)

    def refill_slots():
        for k, s in enumerate(slots):
            lo = 0 if k % 2 else max(0, len(pool) - max(1, len(pool) // 4))
            s.load_state_dict(pool[int(rng.integers(lo, len(pool)))])
            s.eval()

    refill_slots()
    print(f"[init] {a.init} iter {start_it} | pool {len(pool)} | lr {lr:.1e} ent {a.ent} anchor {a.anchor} "
          f"beta {a.anchor_beta}" + (f" -> {a.anchor_beta_final} over {a.iters} it" if a.anchor_beta_final is not None
                                     else "") + f" | walker {a.walker} | opp scripted {a.opp_scripted}", flush=True)

    env = GpuFootballEnv(GpuEnvCfg(
        episode_s=a.episode_s, random_kickoff_prob=a.random_kickoff_prob,
        reward=RewardCfg(goal=a.w_goal, ball=a.w_ball, approach=a.w_approach, fall=a.w_fall), actions=gk["actions"],
        physics=GpuPhysicsCfg(num_worlds=a.worlds, device=str(dev), seed=a.seed, walker=gk["walker"],
                              n_per_team=NPT, pitch=gk["pitch"])))
    import dataclasses
    layer = O.OptionLayer(env.phys, dataclasses.replace(O.SkillCfg(), kick_mode=a.kick_mode,
                                                        lineup_commit_s=a.lineup_commit_s),
                          walker_names=(a.walker,), seed=a.seed)
    env.phys.option_layer = layer
    hcfg = hier_cfg(a.opp_scripted)
    W, T = a.worlds, a.horizon
    obs, cobs = env.reset_all()

    probs = torch.tensor([a.p_self, a.p_past, a.p_scripted], device=dev)

    def sample_modes(n):
        return (torch.multinomial(probs.expand(n, -1), 1, generator=gen).squeeze(1),
                torch.randint(0, 2, (n,), generator=gen, device=dev),
                torch.randint(0, a.past_slots, (n,), generator=gen, device=dev))

    mode, learner, slot = sample_modes(W)
    full_ep = torch.zeros(W, dtype=torch.bool, device=dev)
    ep_falls = torch.zeros(W, device=dev)
    ep_stats = []

    log_path = os.path.join(run_dir, "log.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    logw = csv.writer(log_f)
    cols = ["iter", "steps", "fps", "rew", "ent", "vloss", "pg", "kl", "anchor_kl", "lr", "samples", "dec_walk",
            "dec_dribble", "dec_kick", "dec_pass", "mean_k", "max_k", "committed_share", "recovering_share",
            "dropped_nan", "nan_worlds", "kick_requests", "kicks", "kicks_launched", "lineup_timeouts", "ball_gone",
            "dribble_starts", "ep_done", "self_goals", "past_gf", "past_ga", "scr_gf", "scr_ga", "scr_n", "past_n",
            "falls_per_ep", "collect_s", "update_s", "anchor_beta", "explained_var", "clipfrac", "rew_all"]
    if new_log:
        logw.writerow(cols)
    else:
        with open(log_path, newline="") as hf:
            header = set(next(csv.reader(hf), []))
        cols = [c for c in cols if c in header]    # resuming a run whose log predates new columns: keep its header
    total_steps = 0
    t_start = time.time()
    team_of = torch.tensor([0] * NPT + [1] * NPT, device=dev)

    B_obs = torch.zeros(T, W, N, AD, device=dev)
    B_cobs = torch.zeros(T, W, N, CD, device=dev)
    B_act = torch.zeros(T, W, N, dtype=torch.long, device=dev)
    B_logp = torch.zeros(T, W, N, device=dev)
    B_rew = torch.zeros(T, W, N, device=dev)
    B_done = torch.zeros(T, W, dtype=torch.bool, device=dev)
    B_nan = torch.zeros(T, W, dtype=torch.bool, device=dev)
    B_fval = torch.zeros(T, W, N, device=dev)
    B_dec = torch.zeros(T, W, N, dtype=torch.bool, device=dev)
    B_learn = torch.zeros(T, W, N, dtype=torch.bool, device=dev)
    B_mask = torch.ones(T, W, N, S.N_OPTIONS, dtype=torch.bool, device=dev) if a.action_mask else None
    scr_hist, past_hist = [], []
    stat_keys = ("kick_requests", "kicks", "kicks_launched", "lineup_timeouts", "ball_gone", "dribble_starts")

    for it in range(start_it, start_it + a.iters):
        if (it - start_it) % a.snapshot_swap == 0:
            refill_slots()
        t0 = time.time()
        net.eval()
        nan_it_t = torch.zeros((), dtype=torch.long, device=dev)
        n_comm_t = torch.zeros((), device=dev)
        n_rec_t = torch.zeros((), device=dev)
        st0 = {k: float(layer.stats_t[k].sum()) for k in stat_keys}
        with torch.no_grad():
            for t in range(T):
                st = env.state()
                sobs, scobs = S.selector_obs(obs, cobs, layer)
                dm = S.decision_mask(layer, env.phys.recovering)
                n_comm_t += layer.committed().float().mean()
                n_rec_t += env.phys.recovering.float().mean()
                logits_t = net.actor(sobs)
                if B_mask is not None:
                    am = S.action_mask(st, layer.cfg.dribble_lost_m, layer.cfg.ball_gone_m)
                    B_mask[t] = am
                    logits_t = S.apply_action_mask(logits_t, am)
                dist = torch.distributions.Categorical(logits=logits_t)
                act = dist.sample()
                logp = dist.log_prob(act)
                opp = (team_of[None] != learner[:, None]) & (mode[:, None] != 0)          # (W, N)
                if (mode == 1).any():
                    for k, s in enumerate(slots):
                        wk = (mode == 1) & (slot == k)
                        if wk.any():
                            slg = s.actor(sobs[wk])
                            if B_mask is not None:
                                slg = S.apply_action_mask(slg, am[wk])
                            ak = torch.distributions.Categorical(logits=slg).sample()
                            act[wk] = torch.where(opp[wk], ak, act[wk])
                ws = (mode == 2)[:, None] & opp
                hwalk = None
                if ws.any():
                    ha, hwalk = hier_selector_actions(st, env.pitch, layer, hcfg)
                    act = torch.where(ws, ha, act)
                walk = S.apply_actions(layer, act, st, env.pitch, decide=dm | ws)   # learner + past: masked as in gpu_play
                if hwalk is not None:
                    walk = torch.where(ws, hwalk, walk)      # the scripted team's own walk twist (= gpu_play hier)
                B_obs[t], B_cobs[t], B_act[t], B_logp[t] = sobs, scobs, act, logp
                B_dec[t] = dm & ~opp
                B_learn[t] = ~opp
                obs, cobs, r, done, info = env.step(walk)
                B_rew[t] = r
                ep_falls += info["falls_team"].sum(1).float()
                nan_it_t += info["nan_worlds"].sum()
                full_ep = full_ep & ~info["nan_worlds"]
                B_done[t], B_nan[t] = done, info["nan_worlds"]
                if done.any():
                    ids = torch.nonzero(done).squeeze(1)
                    oo = layer.option_obs(S.T_PHASE_NORM)[ids]
                    B_fval[t].zero_()
                    B_fval[t, ids] = net.value(torch.cat([cobs[ids], oo], -1))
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
                    obs, cobs = env.observe_ids(ids, obs, cobs)
            last_v = net.value(S.selector_obs(obs, cobs, layer)[1])
            B_val = torch.cat([net.value(B_cobs[t0_:t0_ + 4]) for t0_ in range(0, T, 4)])
        nan_it = int(nan_it_t.item())
        n_comm = float(n_comm_t.item())
        n_rec = float(n_rec_t.item())
        collect_s = time.time() - t0
        total_steps += T * W

        t1 = time.time()
        adv, valid, kk = smdp_gae(B_rew, B_done[..., None], B_dec, B_val, B_fval, last_v, a.gamma, a.lam,
                                  nan=B_nan[..., None])
        c_adv, c_valid, _ = smdp_gae(B_rew, B_done[..., None], torch.ones_like(B_dec), B_val, B_fval, last_v,
                                     a.gamma, a.lam, nan=B_nan[..., None])
        c_ret = c_adv + B_val
        sel = valid.reshape(-1)
        c_sel = (c_valid & B_learn).reshape(-1)
        f_obs = B_obs.reshape(-1, AD)[sel]
        f_act, f_logp, f_adv = B_act.reshape(-1)[sel], B_logp.reshape(-1)[sel], adv.reshape(-1)[sel]
        f_mask = B_mask.reshape(-1, S.N_OPTIONS)[sel] if B_mask is not None else None
        fc_cobs, fc_ret, fc_val = B_cobs.reshape(-1, CD)[c_sel], c_ret.reshape(-1)[c_sel], B_val.reshape(-1)[c_sel]
        n_s, n_c = f_obs.shape[0], fc_cobs.shape[0]
        kv = kk.reshape(-1)[sel].float()
        dec_share = {g: float(((f_act >= sl.start) & (f_act < sl.stop)).float().mean()) if n_s else 0.0
                     for g, sl in S.ACTION_GROUPS.items()}
        dropped = int((B_dec & ~valid).sum())
        var_y = float(fc_ret.var(unbiased=False)) if n_c > 0 else 0.0
        explained_var = float(1.0 - (fc_ret - fc_val).var(unbiased=False) / var_y) if var_y > 1e-8 else float("nan")
        stats = dict(ent=0.0, vloss=0.0, pg=0.0, kl=0.0, anchor_kl=0.0, clipfrac=0.0)
        for g in opt.param_groups:
            g["lr"] = lr
        warm = (it - start_it) < a.critic_warmup
        beta = anchor_beta_at(it - start_it, a.anchor_beta, a.anchor_beta_final, a.iters)
        net.train()
        n_a_upd = n_c_upd = 0
        for _ in range(a.epochs):
            if not warm and n_s > 0:
                perm = torch.randperm(n_s, device=dev)
                for s0 in range(0, n_s, a.minibatch):
                    idx = perm[s0:s0 + a.minibatch]
                    if len(idx) == 0:
                        continue
                    lg = net.actor(f_obs[idx])
                    if f_mask is not None:
                        lg = S.apply_action_mask(lg, f_mask[idx])
                    dist = torch.distributions.Categorical(logits=lg)
                    logp = dist.log_prob(f_act[idx])
                    ratio = torch.exp(logp - f_logp[idx])
                    ad = f_adv[idx]
                    ad = (ad - ad.mean()) / (ad.std(unbiased=False) + 1e-8)
                    pg = -torch.min(ratio * ad, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * ad).mean()
                    ent = dist.entropy().mean()
                    loss = pg - a.ent * ent
                    if anchor is not None:
                        with torch.no_grad():
                            alg = anchor.actor(f_obs[idx])
                            if f_mask is not None:
                                alg = S.apply_action_mask(alg, f_mask[idx])
                            lp_anchor = torch.log_softmax(alg, -1)
                        with torch.set_grad_enabled(beta > 0 and not warm):
                            akl = anchor_kl(dist.logits, lp_anchor, mode=a.anchor_kl_mode)
                        loss = add_anchor(loss, akl, beta, warm)
                        stats["anchor_kl"] += akl.item()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.actor.parameters(), 1.0)
                    opt.step()
                    with torch.no_grad():
                        stats["kl"] += ((ratio - 1) - torch.log(ratio)).mean().item()
                        stats["clipfrac"] += ((ratio - 1.0).abs() > a.clip).float().mean().item()
                    stats["ent"] += ent.item(); stats["pg"] += pg.item()
                    n_a_upd += 1
            if n_c > 0:
                perm_c = torch.randperm(n_c, device=dev)
                for s0 in range(0, n_c, a.minibatch):
                    idx = perm_c[s0:s0 + a.minibatch]
                    if len(idx) == 0:
                        continue
                    v = net.value(fc_cobs[idx])
                    v_clip = fc_val[idx] + torch.clamp(v - fc_val[idx], -a.clip * 5, a.clip * 5)
                    vloss = 0.5 * torch.max((v - fc_ret[idx]) ** 2, (v_clip - fc_ret[idx]) ** 2).mean()
                    opt.zero_grad()
                    (0.5 * vloss).backward()
                    torch.nn.utils.clip_grad_norm_(net.critic.parameters(), 1.0)
                    opt.step()
                    stats["vloss"] += vloss.item()
                    n_c_upd += 1
        for k in ("ent", "pg", "kl", "anchor_kl", "clipfrac"):
            stats[k] /= max(1, n_a_upd)
        stats["vloss"] /= max(1, n_c_upd)
        if a.kl_target > 0 and not warm:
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
        mrew = float(B_rew[B_dec].mean()) if B_dec.any() else float("nan")
        rew_all = float(B_rew[B_learn].mean()) if B_learn.any() else float("nan")
        st1 = {k: float(layer.stats_t[k].sum()) - st0[k] for k in stat_keys}
        row = dict(iter=it, steps=total_steps, fps=round(fps), rew=mrew, ent=stats["ent"], vloss=stats["vloss"],
                   pg=stats["pg"], kl=stats["kl"], anchor_kl=stats["anchor_kl"], lr=lr, samples=n_s,
                   dec_walk=dec_share["walk"], dec_dribble=dec_share["dribble"], dec_kick=dec_share["kick"],
                   dec_pass=dec_share["pass"], mean_k=float(kv.mean()) if n_s else float("nan"),
                   max_k=int(kv.max()) if n_s else 0, committed_share=n_comm / T, recovering_share=n_rec / T,
                   dropped_nan=dropped, nan_worlds=nan_it, **st1, ep_done=len(ep_stats), self_goals=self_goals,
                   past_gf=pgf, past_ga=pga, scr_gf=sgf, scr_ga=sga, scr_n=sn, past_n=pn, falls_per_ep=falls,
                   collect_s=round(collect_s, 1), update_s=round(update_s, 1), anchor_beta=beta,
                   explained_var=explained_var, clipfrac=stats["clipfrac"], rew_all=rew_all)
        logw.writerow([row[c] for c in cols])
        log_f.flush()
        el = time.time() - t_start
        print(f"it {it:5d} | {collect_s + update_s:5.1f} s/it (collect {collect_s:.1f} upd {update_s:.1f}) | "
              f"{n_s} samples, k mean {row['mean_k']:.2f} max {row['max_k']} | dec walk {dec_share['walk']:.2f} "
              f"drib {dec_share['dribble']:.3f} kick {dec_share['kick']:.3f} pass {dec_share['pass']:.3f} | "
              f"committed {row['committed_share']:.3f} rec {row['recovering_share']:.3f} | kicks {st1['kicks']:.0f} "
              f"launched {st1['kicks_launched']:.0f} timeouts {st1['lineup_timeouts']:.0f} | rew {mrew:+.4f} "
              f"ent {stats['ent']:.2f} vl {stats['vloss']:.3f} kl {stats['kl']:.4f} akl {stats['anchor_kl']:.3f} b {beta:.3f} "
              f"lr {lr:.1e} | eps {len(ep_stats)} vs past {pgf:.2f}-{pga:.2f} (n={pn}) | vs {a.opp_scripted} "
              f"{sgf:.2f}-{sga:.2f} (n={sn}) | falls/ep {falls:.2f} | nan worlds {nan_it} (dropped {dropped}) | "
              f"{el / 60:.0f} min" + (" | critic warm-up" if warm else ""), flush=True)
        if (it + 1 - start_it) % a.snapshot_every == 0:
            pool.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        ev = a.eval_every > 0 and (it + 1 - start_it) % a.eval_every == 0
        if (it + 1) % a.save_every == 0 or it == start_it + a.iters - 1 or ev:
            ckp = make_ckpt(net, opt, it + 1, a, lr, NPT)
            torch.save(ckp, os.path.join(run_dir, f"model_{it + 1}.pt"))
            torch.save(ckp, os.path.join(run_dir, "policy.pt"))
        if ev and a.eval_cmd:
            import subprocess
            subprocess.Popen(a.eval_cmd.format(ckpt=os.path.join(run_dir, f"model_{it + 1}.pt"), it=it + 1),
                             shell=True, start_new_session=True)
        scr_hist.append(sgf - sga)
        past_hist.append(pgf - pga)
        stop_file = os.path.join(run_dir, "STOP")
        plateau = should_stop_plateau(scr_hist, past_hist, it + 1 - start_it, a.plateau_min_iters,
                                      a.plateau_window, a.plateau_patience, a.plateau_delta, a.plateau_past_delta)
        if os.path.exists(stop_file) or plateau:
            reason = f"{stop_file} found" if os.path.exists(stop_file) else (
                f"plateau (patience={a.plateau_patience}, window={a.plateau_window}, "
                f"delta={a.plateau_delta}, past_delta={a.plateau_past_delta})")
            print(f"[stop] {reason} after it {it}: saving and stopping", flush=True)
            ckp = make_ckpt(net, opt, it + 1, a, lr, NPT)
            torch.save(ckp, os.path.join(run_dir, f"model_{it + 1}.pt"))
            torch.save(ckp, os.path.join(run_dir, "policy.pt"))
            break


if __name__ == "__main__":
    main()
