#!/usr/bin/env python3
"""Behaviour cloning (+ DAgger) of the skill selector (football/selector.py) from the scripted
hierarchical team, on the GPU game with the option layer.

Teacher per world: hier-dribble (--p-hier-dribble, default 0.9) or hier (kick + dribble, the rest,
so the KICK logit is not dead). The teacher's (option, target) maps exactly onto selector actions
(selector.hier_to_selector; PASS never appears: PPO has to find it). Opponent per world, uniform:
the walk-only scripted team, hier-dribble, or a learned walk-only HL (--opp-net, model_1250).

Round 0: the teacher drives the learner team (its own walk twists, exactly as in gpu_play) and
labels every decision (selector.decision_mask: option free, not in the get-up). hier-dribble
opponents are recorded too (they are the teacher). Each DAgger round: the current clone drives
the learner team (sampled), the teacher still labels its states.

  uv run scripts/football/game/bc_selector.py --out football/runs/<name> --worlds 1024 --dagger 2

Writes <out>/model_0.pt (actor = clone, critic untrained; selector=True) and bc_log.json.
"""
import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import sys
import time

import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import options as O
from mjlab_microduck.football import selector as S
from mjlab_microduck.football.gpu_env import GpuEnvCfg, GpuFootballEnv, scripted_team_t
from mjlab_microduck.football.gpu_physics import GpuPhysicsCfg
from mjlab_microduck.football.hier_team import hier_cfg
from mjlab_microduck.football.policy import ActorCritic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_play import add_game_args, game_kw  # noqa: E402
from train_hier_gpu import hier_selector_actions, make_ckpt  # noqa: E402

OPP_SCRIPTED, OPP_HD, OPP_NET = 0, 1, 2


@torch.no_grad()
def collect(a, gk, clone, seed, dev, opp_net):
    """One round: W worlds x one episode. Returns X (n, 69), Y (n,) long, info dict."""
    NPT = a.n_per_team
    N = 2 * NPT
    env = GpuFootballEnv(GpuEnvCfg(episode_s=a.episode_s, random_kickoff_prob=a.random_kickoff_prob, stagger=False,
                                   actions=gk["actions"],
                                   physics=GpuPhysicsCfg(num_worlds=a.worlds, device=str(dev), seed=seed,
                                                         walker=gk["walker"], n_per_team=NPT, pitch=gk["pitch"])))
    import dataclasses
    from mjlab_microduck.football.hier_team import needs_reach_kick
    km = a.kick_mode or ("reach" if needs_reach_kick(a.teacher) or needs_reach_kick(a.teacher_alt) else "lineup")
    layer = O.OptionLayer(env.phys, dataclasses.replace(O.SkillCfg(), kick_mode=km), walker_names=(a.walker,), seed=seed)
    env.phys.option_layer = layer
    obs, cobs = env.reset_all()
    env.t.zero_()
    W = a.worlds
    g = torch.Generator(device=dev)
    g.manual_seed(seed + 7)
    learner = torch.randint(0, 2, (W,), generator=g, device=dev)
    teacher_h = torch.rand(W, generator=g, device=dev) >= a.p_teacher               # True: the alt teacher teaches
    opp_t = torch.randint(0, 3 if opp_net is not None else 2, (W,), generator=g, device=dev)
    team_of = torch.tensor([0] * NPT + [1] * NPT, device=dev)
    lm = team_of[None] == learner[:, None]                                           # (W, N) learner robots
    cfg_hd, cfg_t, cfg_alt = hier_cfg("hier-dribble"), hier_cfg(a.teacher), hier_cfg(a.teacher_alt)
    X, Y = [], []
    agree = n_dec = 0.0
    nanw = torch.zeros(W, dtype=torch.bool, device=dev)          # NaN-reset worlds: zeroed obs, not recorded
    for _ in range(int(round(a.episode_s / F.HL_DT))):
        st = env.state()
        sobs, _ = S.selector_obs(obs, None, layer)
        dm = S.decision_mask(layer, env.phys.recovering)
        cache = {}

        def acts_of(spec, cfg):           # each distinct spec once per step (hier-dyn keeps per-robot role state)
            if spec not in cache:
                cache[spec] = hier_selector_actions(st, env.pitch, layer, cfg)
            return cache[spec]
        hd_a, hd_w = acts_of("hier-dribble", cfg_hd)
        t_a, t_w = acts_of(a.teacher, cfg_t)
        al_a, al_w = acts_of(a.teacher_alt, cfg_alt) if a.p_teacher < 1.0 else (t_a, t_w)
        lab = torch.where(teacher_h[:, None], al_a, t_a)
        lab_w = torch.where(teacher_h[:, None], al_w, t_w)
        # opponents
        sc = torch.cat([scripted_team_t(st, 0, env.pitch), scripted_team_t(st, 1, env.pitch)], 1)
        opp_a, opp_w = sc, sc
        hd_opp = (opp_t == OPP_HD)[:, None] & ~lm
        opp_a, opp_w = torch.where(hd_opp, hd_a, opp_a), torch.where(hd_opp, hd_w, opp_w)
        if opp_net is not None and (opp_t == OPP_NET).any():
            na = opp_net.actor(obs).argmax(-1)
            m = (opp_t == OPP_NET)[:, None]
            opp_a, opp_w = torch.where(m, na, opp_a), torch.where(m, na, opp_w)
        # learner team
        if clone is None:
            act = torch.where(lm, lab, opp_a)
            S.apply_actions(layer, act, st, env.pitch)
            lm_walk = torch.where(lab < S.N_WALK, lab_w, 0)              # skills send 0 (stand), matching DAgger/PPO/gpu_play
            walk = torch.where(lm, lm_walk, opp_w)
        else:
            ca = torch.distributions.Categorical(logits=clone.actor(sobs)).sample()
            act = torch.where(lm, ca, opp_a)
            walk = S.apply_actions(layer, act, st, env.pitch, decide=dm | ~lm)
            walk = torch.where(lm, walk, opp_w)
            agree += float(((ca == lab) & dm & lm).sum())
        n_dec += float((dm & lm).sum())
        rec = dm & (lm | (hd_opp & (a.teacher == "hier-dribble") & a.record_opp)) & ~nanw[:, None]
        X.append(sobs[rec])
        Y.append(torch.where(lm, lab, hd_a)[rec])
        obs, cobs, _, _, info = env.step(walk)
        nanw |= info["nan_worlds"]
    sc = env.score.float()
    gl = torch.where(learner == 0, sc[:, 0] - sc[:, 1], sc[:, 1] - sc[:, 0])
    ok = ~nanw
    info = dict(samples=int(sum(len(y) for y in Y)), learner_goal_diff={
        n: float(gl[(opp_t == k) & ok].mean()) for k, n in ((0, "scripted"), (1, "hier-dribble"), (2, "net"))
        if ((opp_t == k) & ok).any()},
        nan_worlds=int(nanw.sum()), clone_teacher_agreement=(agree / max(n_dec, 1)) if clone is not None else None)
    del env, layer
    torch.cuda.empty_cache()
    return torch.cat(X), torch.cat(Y), info


def train_bc(net, X, Y, epochs, lr=1e-3, batch=8192, seed=0, label_smoothing=0.0):
    opt = torch.optim.Adam(net.actor.parameters(), lr=lr)
    gen = torch.Generator(device=X.device)
    gen.manual_seed(seed)
    n = len(X)
    perm0 = torch.randperm(n, device=X.device, generator=gen)
    val, tr = perm0[: n // 20], perm0[n // 20:]
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device=X.device, generator=gen)]
        tot = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            loss = torch.nn.functional.cross_entropy(net.actor(X[idx]), Y[idx], label_smoothing=label_smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d} train CE {tot / len(tr):.4f}", flush=True)
    with torch.no_grad():
        pred = torch.cat([net.actor(X[val[s:s + 65536]]).argmax(-1) for s in range(0, len(val), 65536)])
    yv = Y[val]
    with torch.no_grad():
        pr = torch.cat([torch.softmax(net.actor(X[val[s:s + 65536]]), -1) for s in range(0, len(val), 65536)])
    rep = dict(val_acc=float((pred == yv).float().mean()), mean_prob={
        g: float(pr[:, sl].sum(-1).mean()) for g, sl in S.ACTION_GROUPS.items()})
    for gname, sl in S.ACTION_GROUPS.items():
        inl = (yv >= sl.start) & (yv < sl.stop)
        inp = (pred >= sl.start) & (pred < sl.stop)
        rep[f"{gname}_label_share"] = float(inl.float().mean())
        rep[f"{gname}_recall"] = float((inl & inp).sum() / inl.sum().clamp(min=1))
        rep[f"{gname}_precision"] = float((inl & inp).sum() / inp.sum().clamp(min=1))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--episode-s", type=float, default=60.0)
    ap.add_argument("--random-kickoff-prob", type=float, default=0.5)
    ap.add_argument("--dagger", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--teacher", default="hier-dribble", help="hier_team spec that labels (and drives in round 0)")
    ap.add_argument("--teacher-alt", default="hier", help="second teacher in 1 - p_teacher of the worlds")
    ap.add_argument("--p-teacher", type=float, default=0.9)
    ap.add_argument("--no-record-opp", dest="record_opp", action="store_false",
                    help="don't add hier-dribble OPPONENTS' decisions as data when hier-dribble teaches (3v3 recipe did)")
    ap.add_argument("--kick-mode", choices=["lineup", "reach"], default=None,
                    help="option-layer KICK (default: reach if a teacher spec needs it)")
    ap.add_argument("--label-smoothing", type=float, default=0.03,
                    help="keeps a probability floor (~eps/15) on options the teacher never uses (PASS, 3 twists): "
                         "without it PPO sampled PASS 0 times in 540k decisions (14 Dec)")
    ap.add_argument("--opp-net", default="football/runs/gpu-selfplay-from-v4-it950/model_1250.pt",
                    help="walk-only learned HL opponent ('' = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    add_game_args(ap)
    ap.set_defaults(walker="avgvx-guard")
    a = ap.parse_args()
    gk = game_kw(a)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    opp_net = None
    if a.opp_net:
        ck = torch.load(a.opp_net, map_location=dev, weights_only=False)
        opp_net = ActorCritic(tuple(ck.get("hidden", (256, 256))), ck.get("n_per_team", F.N_PER_TEAM)).to(dev)
        opp_net.load_state_dict(ck["model"])
        opp_net.eval()
    net = S.SelectorAC(n_per_team=a.n_per_team).to(dev)
    log = dict(args=vars(a), rounds=[])
    t0 = time.time()
    X, Y, info = collect(a, gk, None, a.seed * 1000 + 1, dev, opp_net)
    print(f"round 0 (teacher drives): {len(X)} samples ({time.time() - t0:.0f} s) | label histogram "
          f"{torch.bincount(Y, minlength=S.N_OPTIONS).tolist()} | {info}", flush=True)
    rep = train_bc(net, X, Y, a.epochs, seed=a.seed, label_smoothing=a.label_smoothing)
    print(f"  {rep}", flush=True)
    log["rounds"].append(dict(round=0, collect=info, bc=rep, total=len(X), t=time.time() - t0))
    for r in range(a.dagger):
        Xd, Yd, info = collect(a, gk, net, a.seed * 1000 + 101 + r, dev, opp_net)
        X, Y = torch.cat([X, Xd]), torch.cat([Y, Yd])
        print(f"dagger round {r + 1}: +{len(Xd)} samples, total {len(X)} ({time.time() - t0:.0f} s) | {info}",
              flush=True)
        rep = train_bc(net, X, Y, a.epochs, seed=a.seed + r + 1, label_smoothing=a.label_smoothing)
        print(f"  {rep}", flush=True)
        log["rounds"].append(dict(round=r + 1, collect=info, bc=rep, total=len(X), t=time.time() - t0))
    a.walker = gk["walker"]
    from mjlab_microduck.football.hier_team import needs_reach_kick
    a.kick_mode = a.kick_mode or ("reach" if needs_reach_kick(a.teacher) or needs_reach_kick(a.teacher_alt) else "lineup")
    ck = make_ckpt(net, None, 0, a, 0.0, a.n_per_team)
    ck["bc"] = log["rounds"][-1]["bc"]
    torch.save(ck, os.path.join(a.out, "model_0.pt"))
    torch.save(ck, os.path.join(a.out, "policy.pt"))
    json.dump(log, open(os.path.join(a.out, "bc_log.json"), "w"), indent=1)
    print(f"saved {a.out}/model_0.pt ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
