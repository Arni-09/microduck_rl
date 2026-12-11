"""Football policy (actor) / centralized critic networks and team controllers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from mjlab_microduck.football import field as F
from mjlab_microduck.football import scripted
from mjlab_microduck.football.obs import actor_dim, critic_dim


def mlp(i, o, h=(256, 256)):
    layers, d = [], i
    for k in h:
        layers += [nn.Linear(d, k), nn.ELU()]
        d = k
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """One network per team size (the obs width depends on it): n_per_team is stored in
    checkpoints as `n_per_team` (absent = 3, the bare-agent runs)."""

    def __init__(self, hidden=(256, 256), n_per_team=F.N_PER_TEAM):
        super().__init__()
        self.n_per_team = n_per_team
        self.actor = mlp(actor_dim(n_per_team), F.N_ACTIONS, hidden)
        self.critic = mlp(critic_dim(n_per_team), 1, hidden)
        nn.init.zeros_(self.actor[-1].bias)
        self.actor[-1].weight.data.mul_(0.01)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.actor(obs))

    def value(self, cobs):
        return self.critic(cobs).squeeze(-1)


class NumpyActor:
    """The actor MLP (Linear-ELU-Linear-ELU-Linear) in numpy: cheap batch-6 inference
    inside CPU simulation workers (scripts/football/game/bc.py), no torch there."""

    def __init__(self, sd):
        self.W = [(np.asarray(sd[f"actor.{k}.weight"]).T.copy(), np.asarray(sd[f"actor.{k}.bias"]).copy())
                  for k in (0, 2, 4)]

    def logits(self, x):
        for i, (w, b) in enumerate(self.W):
            x = x @ w + b
            if i < 2:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x

    def sample(self, x, rng):
        lg = self.logits(x)
        lg = lg - lg.max(-1, keepdims=True)
        logp_all = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
        g = -np.log(-np.log(rng.random(lg.shape)))
        a = np.argmax(lg + g, -1)
        return a, logp_all[np.arange(len(a)), a]


# ----------------------------------------------------------------- controllers
class TeamController:
    """Maps (world state, actor obs of the team's players, team id) -> actions."""
    name = "base"

    def act(self, state, obs, team):
        raise NotImplementedError


class Scripted(TeamController):
    name = "scripted"

    def act(self, state, obs, team):
        return scripted.team_actions(state, team, len(obs))


class Stand(TeamController):
    name = "stand"

    def act(self, state, obs, team):
        return np.zeros(len(obs), dtype=np.int64)


class RandomCtl(TeamController):
    """Random primitive, held for ~1 s (fresh random every step just jitters)."""
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.cur = None

    def act(self, state, obs, team):
        if self.cur is None or self.rng.random() < 0.1:
            self.cur = self.rng.integers(0, F.N_ACTIONS, len(obs))
        return self.cur


class NetController(TeamController):
    def __init__(self, path, greedy=True, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.net = ActorCritic(tuple(ck.get("hidden", (256, 256))), ck.get("n_per_team", F.N_PER_TEAM))
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.greedy = greedy
        self.name = f"net:{path}"

    @torch.no_grad()
    def act(self, state, obs, team):
        logits = self.net.actor(torch.as_tensor(obs, dtype=torch.float32))
        if self.greedy:
            return logits.argmax(-1).numpy()
        return torch.distributions.Categorical(logits=logits).sample().numpy()


def make_controller(spec: str, seed=0) -> TeamController:
    if spec == "scripted":
        return Scripted()
    if spec == "stand":
        return Stand()
    if spec == "random":
        return RandomCtl(seed)
    if spec.startswith("sample:"):
        return NetController(spec.split(":", 1)[1], greedy=False)
    return NetController(spec, greedy=True)
