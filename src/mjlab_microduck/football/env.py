"""3v3 football game on top of FootballPhysics: kickoffs, episode clock, rewards.

Rewards are per player, all in the player's TEAM frame:
  goal      +GOAL_REWARD to every player of the scoring team, -GOAL_REWARD to
            every player of the conceding team (zero-sum);
  ball      potential-based: w_ball * (gamma * Phi' - Phi), Phi = -dist(ball,
            opponent goal) (also zero-sum in effect: what brings the ball nearer
            one goal takes it from the other);
  approach  potential-based: Phi = -min over the team's upright players of
            dist(player, ball) (somebody should go to the ball), credited to the
            player that was the team's closest at the previous step only (its
            action is what moved Phi; team-sharing it drowned the signal);
  fall      -w_fall when a player newly falls (tilt > 60 deg).
Potential-based terms pay for progress, never for holding a state, so they
cannot be farmed (AGENTS.md: no jackpots). A goal resets to the kickoff
formation (both teams); an episode is a fixed-length match segment.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dfield

import numpy as np

from mjlab_microduck.football import field as F
from mjlab_microduck.football.obs import build_obs, team_frame
from mjlab_microduck.football.physics import FootballPhysics, PhysicsCfg


@dataclass
class RewardCfg:
    goal: float = 10.0
    ball: float = 2.0         # per metre of ball progress toward the opponent goal
    approach: float = 0.5     # per metre the team's closest player gains on the ball
    fall: float = 1.0
    # Shaping uses plain potential differences (gamma = 1): with gamma < 1 and a
    # negative potential, (gamma - 1) * Phi is a per-step bonus for keeping the
    # ball FAR from the goal over a truncated episode.
    gamma: float = 1.0


@dataclass
class EnvCfg:
    episode_s: float = 60.0
    physics: PhysicsCfg = dfield(default_factory=PhysicsCfg)
    reward: RewardCfg = dfield(default_factory=RewardCfg)
    random_kickoff_prob: float = 0.5   # else formation kickoff; random = scattered players + ball


class FootballEnv:
    def __init__(self, cfg: EnvCfg = EnvCfg()):
        self.cfg = cfg
        self.phys = FootballPhysics(cfg.physics)
        self.rng = self.phys.rng
        self.n = self.phys.n
        self.npt = cfg.physics.n_per_team
        self.pitch = cfg.physics.pitch
        self.max_steps = int(round(cfg.episode_s / F.HL_DT))
        self.prev_actions = np.zeros(self.n, dtype=np.int64)
        self.score = np.zeros(2, dtype=np.int64)

    # ------------------------------------------------------------------
    def _random_layout(self):
        """Scattered players and ball: diverse game situations from step 0."""
        L2, W2 = self.pitch.L2, self.pitch.W2
        pts = []
        for i in range(self.n):
            for _ in range(100):
                p = np.array([self.rng.uniform(-L2 + 0.2, L2 - 0.2),
                              self.rng.uniform(-W2 + 0.2, W2 - 0.2)])
                if all(np.linalg.norm(p - q[:2]) > 0.3 for q in pts):
                    break
            pts.append(np.array([p[0], p[1], self.rng.uniform(-np.pi, np.pi)]))
        for _ in range(100):
            ball = np.array([self.rng.uniform(-L2 + 0.3, L2 - 0.3), self.rng.uniform(-W2 + 0.2, W2 - 0.2)])
            if all(np.linalg.norm(ball - q[:2]) > 0.2 for q in pts):
                break
        return np.array(pts), ball

    def _kickoff(self, random_ok=True):
        if random_ok and self.rng.random() < self.cfg.random_kickoff_prob:
            players, ball = self._random_layout()
            self.phys.reset(players=players, ball=tuple(ball))
        else:
            self.phys.reset()
        self.prev_actions[:] = 0
        st = self.phys.state()
        self._phi = self._potentials(st)
        self._closest = self._closest_players(st)

    def reset(self):
        self.t = 0
        self.score[:] = 0
        self._kickoff(random_ok=True)
        return self.observe()

    def observe(self):
        self._state = self.phys.state()
        return build_obs(self._state, self.prev_actions, self.npt, self.pitch)

    def state(self):
        return self._state

    # ------------------------------------------------------------------
    def _potentials(self, st):
        """(ball potential per team, approach potential per team), team frames."""
        out_b, out_a = np.zeros(2), np.zeros(2)
        for team in (0, 1):
            s = team_frame(st, team)
            out_b[team] = -np.linalg.norm(s["ball_pos"] - np.array([self.pitch.L2, 0.0]))
            ids = slice(team * self.npt, (team + 1) * self.npt)
            d = np.linalg.norm(s["pos"][ids] - s["ball_pos"], axis=1) + 5.0 * s["fallen"][ids]
            out_a[team] = -d.min()
        return out_b, out_a

    def _closest_players(self, st):
        d = np.linalg.norm(st["pos"] - st["ball_pos"], axis=1) + 5.0 * st["fallen"]
        return [int(np.argmin(d[:self.npt])), self.npt + int(np.argmin(d[self.npt:]))]

    def step(self, actions, callback=None):
        """actions: (n,) ints in [0, N_ACTIONS). Returns obs, critic_obs, rewards (n,),
        done, info. On done the env is NOT reset (call reset())."""
        rc = self.cfg.reward
        was_fallen = self._state["fallen"].copy()
        twists = np.asarray(F.ACTIONS)[actions]
        goal = self.phys.hl_step(twists, callback=callback)
        self.prev_actions = np.asarray(actions).copy()
        self.t += 1
        st = self.phys.state()
        team_of = np.repeat([0, 1], self.npt)
        r = np.zeros(self.n)
        info = {"goal": goal}
        if goal:
            scorer = 0 if goal > 0 else 1
            self.score[scorer] += 1
            r += np.where(team_of == scorer, rc.goal, -rc.goal)
            # Shaping: terminal-like potential step to the goal state (ball in the
            # net: Phi_ball = 0 for the scorer), then a fresh kickoff whose
            # potentials start a new chain (the jump across the reset is not paid).
            phi_b, phi_a = self._phi
            for team in (0, 1):
                tgt = 0.0 if team == scorer else -self.pitch.length
                r[team_of == team] += rc.ball * (rc.gamma * tgt - phi_b[team])
            self._kickoff(random_ok=False)
        else:
            phi_b, phi_a = self._potentials(st)
            for team in (0, 1):
                m = team_of == team
                r[m] += rc.ball * (rc.gamma * phi_b[team] - self._phi[0][team])
                r[self._closest[team]] += rc.approach * (rc.gamma * phi_a[team] - self._phi[1][team])
            self._phi = (phi_b, phi_a)
            self._closest = self._closest_players(st)
            newly = st["fallen"] & ~was_fallen
            r -= rc.fall * newly
            info["falls"] = int(newly.sum())
            info["falls_team"] = (int(newly[: self.npt].sum()), int(newly[self.npt:].sum()))
        done = self.t >= self.max_steps
        obs, cobs = self.observe()
        info["score"] = self.score.copy()
        return obs, cobs, r.astype(np.float32), done, info
