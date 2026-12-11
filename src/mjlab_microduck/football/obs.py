"""Football policy observations, built from the world-frame game state.

Everything is expressed in the TEAM frame (team 0: world frame; team 1: world
rotated by 180 deg) so one policy plays both sides, and egocentric quantities in
the player's body (yaw) frame. Teammates and opponents are sorted by distance
to the observing player (permutation-invariant input order).

Actor obs (ACTOR_DIM): what a robot could plausibly estimate on board with a
head camera + odometry/localization (positions, headings, ball) — no velocities
of other robots. Critic obs adds a canonical global state (centralized critic).
"""

from __future__ import annotations

import numpy as np

from mjlab_microduck.football import field as F

POS_SCALE = 1.0 / (F.FIELD_L / 2)     # fixed, also on other pitches
VEL_SCALE = 1.0 / 0.2
BALL_VEL_SCALE = 1.0 / 0.5



def actor_dim(n_per_team=F.N_PER_TEAM):
    """Own state (20) + 6 per other teammate + 6 per opponent + previous action one-hot."""
    return 2 + 2 + 2 + 1 + 3 + 2 + 2 + 2 + 2 + 2 + (n_per_team - 1) * 6 + n_per_team * 6 + F.N_ACTIONS


def critic_dim(n_per_team=F.N_PER_TEAM):
    """Actor obs + global block (5 per player + ball 4) + one-hot player index in the team."""
    return actor_dim(n_per_team) + 2 * n_per_team * 5 + 4 + n_per_team


ACTOR_DIM = actor_dim()      # 62 for 3v3: the default game
CRITIC_DIM = critic_dim()    # 99


def team_frame(state, team):
    """World-frame state -> team frame (team 1 rotated 180 deg). Returns a new dict."""
    if team == 0:
        return state
    s = dict(state)
    s["pos"] = -state["pos"]
    s["vel"] = -state["vel"]
    s["yaw"] = state["yaw"] + np.pi
    s["ball_pos"] = -state["ball_pos"]
    s["ball_vel"] = -state["ball_vel"]
    return s


def _rot(c, s, v):
    """World(team)->body: rotate vectors v (..., 2) by -yaw given cos/sin."""
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def build_obs(state, prev_actions, n_per_team=F.N_PER_TEAM, pitch=F.DEFAULT_PITCH):
    """state: world-frame dict (pos (n,2), yaw (n,), vel (n,2), fallen (n,), ball_pos (2,),
    ball_vel (2,)); prev_actions (n,) ints. Returns actor (n, ACTOR_DIM), critic (n, CRITIC_DIM)."""
    n = 2 * n_per_team
    actor = np.zeros((n, actor_dim(n_per_team)), dtype=np.float32)
    critic = np.zeros((n, critic_dim(n_per_team)), dtype=np.float32)
    opp_goal = np.array([pitch.L2, 0.0])
    own_goal = np.array([-pitch.L2, 0.0])
    for team in (0, 1):
        s = team_frame(state, team)
        mates = list(range(team * n_per_team, (team + 1) * n_per_team))
        opps = list(range((1 - team) * n_per_team, (2 - team) * n_per_team))
        pos, yaw, vel, fallen = s["pos"], s["yaw"], s["vel"], s["fallen"].astype(np.float32)
        b, bv = s["ball_pos"], s["ball_vel"]
        dball = np.linalg.norm(pos - b, axis=1)
        # Canonical global block (team frame): own team by index, then opponents.
        glob = []
        for j in mates + opps:
            glob += [pos[j, 0] * POS_SCALE, pos[j, 1] * POS_SCALE, np.cos(yaw[j]), np.sin(yaw[j]), fallen[j]]
        glob += [b[0] * POS_SCALE, b[1] * POS_SCALE, bv[0] * BALL_VEL_SCALE, bv[1] * BALL_VEL_SCALE]
        glob = np.array(glob, dtype=np.float32)
        for k, i in enumerate(mates):
            c, si = np.cos(yaw[i]), np.sin(yaw[i])
            o = []
            o += [pos[i, 0] * POS_SCALE, pos[i, 1] * POS_SCALE, c, si]
            o += list(_rot(c, si, vel[i]) * VEL_SCALE) + [fallen[i]]
            rb = _rot(c, si, b - pos[i])
            o += [rb[0] * POS_SCALE, rb[1] * POS_SCALE, dball[i] * POS_SCALE]
            o += [b[0] * POS_SCALE, b[1] * POS_SCALE]
            o += list(_rot(c, si, bv) * BALL_VEL_SCALE) + list(bv * BALL_VEL_SCALE)
            o += list(_rot(c, si, opp_goal - pos[i]) * POS_SCALE)
            o += list(_rot(c, si, own_goal - pos[i]) * POS_SCALE)
            for group in ([j for j in mates if j != i], opps):
                for j in sorted(group, key=lambda j: np.linalg.norm(pos[j] - pos[i])):
                    r = _rot(c, si, pos[j] - pos[i])
                    o += [r[0] * POS_SCALE, r[1] * POS_SCALE, np.cos(yaw[j] - yaw[i]),
                          np.sin(yaw[j] - yaw[i]), fallen[j], dball[j] * POS_SCALE]
            onehot = np.zeros(F.N_ACTIONS, dtype=np.float32)
            onehot[int(prev_actions[i])] = 1.0
            a = np.concatenate([np.array(o, dtype=np.float32), onehot])
            actor[i] = a
            ident = np.zeros(n_per_team, dtype=np.float32)
            ident[k] = 1.0
            critic[i] = np.concatenate([a, glob, ident])
    return actor, critic
