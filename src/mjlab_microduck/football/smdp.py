"""Semi-MDP (SMDP) advantage estimation for the skill selector, as small pure functions.

A robot's DECISION j is taken at tick t_j (HL step, 0.2 s) and stays open for k_j ticks, until
the robot's next decision (or the end of the episode / rollout). Ticks inside an open decision
(committed options: settle / kick / recover; the automatic get-up) carry rewards but no sample,
no log-prob, no gradient. Per robot, over its own chain of decisions:

    R_j     = sum_{i<k_j} gamma^i r_{t_j + i}                    (rewards while the decision is open)
    delta_j = R_j + gamma^{k_j} V(s_{j+1}) - V(s_j)
    A_j     = delta_j + (gamma * lambda)^{k_j} A_{j+1}

Chain ends:
  episode end (time-out) at tick t: V(s_{j+1}) = V(final state of the episode) (`final_values[t]`),
      A_{j+1} = 0: a time-out is not death (train_gpu.py does the same per tick).
  rollout end with a decision still open: V(s_{j+1}) = V(state after the last tick) (`last_values`),
      A_{j+1} = 0 (the standard truncated-GAE bootstrap, now discounted by gamma^k of the open part).
  NaN world (physics blow-up, episode ended by the guard): the open decision has no valid
      continuation; it is dropped from the batch (valid = False). Earlier decisions of that robot
      bootstrap from it normally.

With a decision on every tick (k = 1 everywhere) this is exactly the per-tick GAE of train_gpu.py.
`smdp_gae` runs it backward over ticks with all robots in parallel; `decision_chain` is the
explicit per-robot form (lists), used by the tests as the readable reference.
"""

from __future__ import annotations

import torch


def smdp_gae(rew, done, decision, values, final_values, last_values, gamma, lam, nan=None):
    """rew, values, final_values: (T, *B) float; done (T, *B') bool, broadcastable to rew (e.g. (T, W)
    against (T, W, N): pass done[..., None]); decision (T, *B) bool: a decision was taken at tick t.
    values[t] = V(s_t) (used only where decision); final_values[t] = V(final state) where done[t];
    last_values (*B) = V(state after tick T-1). nan (T, *B') bool: done[t] was a NaN reset.

    Returns adv (T, *B) (0 off decisions), valid (T, *B) bool (decisions to train on),
    k (T, *B) long (ticks each decision stayed open; 0 off decisions)."""
    T = rew.shape[0]
    shape = rew.shape[1:]
    dev = rew.device
    done = done.expand_as(rew) if done.shape != rew.shape else done
    nan = torch.zeros_like(done) if nan is None else (nan.expand_as(rew) if nan.shape != rew.shape else nan)
    adv = torch.zeros_like(rew)
    valid = torch.zeros(rew.shape, dtype=torch.bool, device=dev)
    kk = torch.zeros(rew.shape, dtype=torch.long, device=dev)
    G = torch.zeros(shape, dtype=rew.dtype, device=dev)                  # discounted reward of the open decision, from tick t on
    D = torch.ones(shape, dtype=rew.dtype, device=dev)                   # gamma^(ticks from t to the chain's next point)
    LD = torch.ones(shape, dtype=rew.dtype, device=dev)                  # (gamma * lam)^(same)
    k = torch.zeros(shape, dtype=torch.long, device=dev)
    Vn = last_values.clone()                            # value at the next point
    An = torch.zeros(shape, dtype=rew.dtype, device=dev)                 # advantage at the next point
    ok = torch.ones(shape, dtype=torch.bool, device=dev)
    for t in reversed(range(T)):
        d = done[t]
        # the episode ended after tick t: the open decision's continuation is the final state
        Vn = torch.where(d, final_values[t], Vn)
        An = torch.where(d, 0.0, An)
        ok = torch.where(d, ~nan[t], ok)
        G = torch.where(d, 0.0, G)
        D = torch.where(d, 1.0, D)
        LD = torch.where(d, 1.0, LD)
        k = torch.where(d, 0, k)
        # tick t belongs to the open decision
        G = rew[t] + gamma * G
        D = gamma * D
        LD = gamma * lam * LD
        k = k + 1
        m = decision[t]
        a = G + D * Vn - values[t] + LD * An
        adv[t] = torch.where(m, a, 0.0)
        valid[t] = m & ok
        kk[t] = torch.where(m, k, 0)
        # a decision at t closes the chain segment: it is the next point for earlier ticks
        Vn = torch.where(m, values[t], Vn)
        An = torch.where(m, torch.where(ok, a, 0.0), An)
        ok = torch.where(m, True, ok)
        G = torch.where(m, 0.0, G)
        D = torch.where(m, 1.0, D)
        LD = torch.where(m, 1.0, LD)
        k = torch.where(m, 0, k)
    return adv, valid, kk


def decision_chain(rewards, decisions, gamma):
    """One robot, one episode segment, explicit form. rewards: list of per-tick rewards; decisions:
    list of tick indices where a decision was taken (sorted, first must be 0 for a full chain).
    Returns [(t_j, k_j, R_j)]: R_j = sum_i gamma^i r over the k_j ticks the decision stayed open
    (the online form: while open, R += gamma^k r_t, k += 1)."""
    out = []
    ends = list(decisions[1:]) + [len(rewards)]
    for t0, t1 in zip(decisions, ends):
        R, k = 0.0, 0
        for t in range(t0, t1):
            R += gamma ** k * rewards[t]
            k += 1
        out.append((t0, k, R))
    return out


def chain_gae(chain, values, v_end, gamma, lam):
    """Advantages over one robot's decision chain: chain from decision_chain, values[j] = V(s_j),
    v_end = bootstrap value after the last decision's k ticks."""
    adv = [0.0] * len(chain)
    a_next, v_next = 0.0, v_end
    for j in reversed(range(len(chain))):
        _, k, R = chain[j]
        delta = R + gamma ** k * v_next - values[j]
        adv[j] = delta + (gamma * lam) ** k * a_next
        a_next, v_next = adv[j], values[j]
    return adv
