"""Hand-written baseline team, using the same discrete primitives as the policy.

Roles are reassigned every step:
  attacker  = the upright player closest to the ball: walks to a point behind the
              ball on the ball->opponent-goal line, then walks through the ball
              (velstand's walk-kick), detouring around the ball when on its
              wrong side;
  defender  = of the other two, the one nearer the own goal: holds a spot in
              front of the own goal, shifted toward the ball;
  supporter = trails the ball on the opposite side of the pitch.
"""

from __future__ import annotations

import numpy as np

from mjlab_microduck.football import field as F
from mjlab_microduck.football.obs import team_frame

# Action ids in F.ACTIONS.
STAND, FWD, FWD_SLOW, FWD_L, FWD_R, FWD_SL, FWD_SR, TURN_L, TURN_R, BACK = range(10)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def goto_action(pos, yaw, target, face=None, arrive=0.08, others=None):
    """Primitive that drives a robot at (pos, yaw) toward target; at the target,
    turn to face `face` (a point) if given. `others` (k, 2): robots to steer
    around (a repulsive term bends the heading; walking into a robot just treads
    in place)."""
    d = target - pos
    dist = np.linalg.norm(d)
    if others is not None and len(others) and dist >= arrive:
        steer = d / (dist + 1e-9)
        for o in others:
            r = pos - o
            ro = np.linalg.norm(r)
            ahead = np.dot(-r, steer) > 0
            if ro < 0.35 and ahead and ro < dist:
                steer = steer + 0.06 * r / (ro ** 2 + 1e-6)
        d = steer / (np.linalg.norm(steer) + 1e-9) * dist
    if dist < arrive:
        if face is None:
            return STAND
        a = _wrap(np.arctan2(*(face - pos)[::-1]) - yaw)
        if abs(a) > 0.6:
            return TURN_L if a > 0 else TURN_R
        return STAND
    a = _wrap(np.arctan2(d[1], d[0]) - yaw)
    if dist < 0.3 and abs(a) > 2.4:
        return BACK
    if abs(a) > 1.0:
        return TURN_L if a > 0 else TURN_R
    if abs(a) > 0.35:
        return FWD_L if a > 0 else FWD_R
    if abs(a) > 0.12:
        return FWD_SL if a > 0 else FWD_SR
    return FWD


def _inside(p, pitch, margin=0.12):
    return abs(p[0]) < pitch.L2 - margin and abs(p[1]) < pitch.W2 - margin


def _push_direction(b, goal, pitch=F.DEFAULT_PITCH):
    g = goal - b
    a0 = np.arctan2(g[1], g[0])
    for da in np.radians(np.arange(0, 91, 10)):
        for sgn in ((1,) if da == 0 else (1, -1)):
            a = a0 + sgn * da
            u = np.array([np.cos(a), np.sin(a)])
            if _inside(b - 0.22 * u, pitch):
                return u
    return g / (np.linalg.norm(g) + 1e-9)


def team_actions(state, team, n_per_team=F.N_PER_TEAM, pitch=F.DEFAULT_PITCH):
    s = team_frame(state, team)
    ids = list(range(team * n_per_team, (team + 1) * n_per_team))
    pos, yaw, fallen = s["pos"], s["yaw"], s["fallen"]
    b = s["ball_pos"]
    L2, W2 = pitch.L2, pitch.W2
    goal = np.array([L2, 0.0])
    own = np.array([-L2, 0.0])
    acts = {}
    dball = {i: np.linalg.norm(pos[i] - b) + (10.0 if fallen[i] else 0.0) for i in ids}
    order = sorted(ids, key=lambda i: dball[i])
    attacker = order[0]
    rest = sorted(order[1:], key=lambda i: np.linalg.norm(pos[i] - own))
    defender = rest[0] if rest else None
    supporters = rest[1:]

    # Attacker: push direction = the one closest to "toward the goal" whose
    # approach point behind the ball is inside the field (near a board the
    # straight line to goal would put the approach point behind the board).
    u = _push_direction(b, goal, pitch)
    behind = b - 0.17 * u
    def others(i):
        return np.delete(pos, i, axis=0)

    p = pos[attacker]
    to_ball = b - p
    dist = np.linalg.norm(to_ball)
    aligned = dist > 1e-6 and np.dot(to_ball / dist, u) > np.cos(np.radians(30))
    if aligned and dist < 0.35:
        acts[attacker] = goto_action(p, yaw[attacker], b + 0.3 * u, arrive=0.0, others=others(attacker))
    elif dist < 0.25 and np.dot(-to_ball, u) > 0:
        # On the wrong side of the ball: detour sideways around it.
        perp = np.array([-u[1], u[0]])
        side = 1.0 if np.dot(p - b, perp) > 0 else -1.0
        acts[attacker] = goto_action(p, yaw[attacker], b + 0.25 * side * perp - 0.1 * u, arrive=0.0,
                                     others=others(attacker))
    else:
        acts[attacker] = goto_action(p, yaw[attacker], behind, arrive=0.0, others=others(attacker))

    if defender is not None:
        gm = pitch.goal_w / 2 - 0.05     # the goal mouth (0.25 m)
        tgt = np.array([-L2 + 0.3, np.clip(0.5 * b[1], -gm, gm)])
        acts[defender] = goto_action(pos[defender], yaw[defender], tgt, face=b, others=others(defender))
    for k, i in enumerate(supporters):
        tgt = np.array([np.clip(b[0] - 0.5, -L2 + 0.4, L2 - 0.4),
                        np.clip(-np.sign(b[1] + 1e-6) * 0.45, -W2 + 0.2, W2 - 0.2)])
        acts[i] = goto_action(pos[i], yaw[i], tgt, face=b, others=others(i))
    return np.array([acts[i] for i in ids])


def all_actions(state, n_per_team=F.N_PER_TEAM, pitch=F.DEFAULT_PITCH):
    return np.concatenate([team_actions(state, 0, n_per_team, pitch), team_actions(state, 1, n_per_team, pitch)])
