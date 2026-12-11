"""The GPU football game layer (football/gpu_env.py) must match the numpy originals
(obs.py, scripted.py) exactly: the policy trained on GPU is evaluated on CPU."""

import math

import numpy as np
import pytest
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import scripted
from mjlab_microduck.football.gpu_env import _random_layout_check, build_obs_t, scripted_team_t
from mjlab_microduck.football.obs import build_obs

L2, W2 = F.FIELD_L / 2, F.FIELD_W / 2


def random_states(n, seed=0):
    rng = np.random.default_rng(seed)
    S = []
    for k in range(n):
        pos = np.stack([rng.uniform(-L2, L2, 6), rng.uniform(-W2, W2, 6)], 1)
        if k % 4 == 0:   # crowd around the ball: exercises obstacle avoidance and detours
            pos = rng.normal(0, 0.15, (6, 2)) + rng.uniform(-1, 1, 2)
        ball = np.array([rng.uniform(-L2, L2), rng.uniform(-W2, W2)])
        if k % 5 == 0:   # ball near a board/corner: exercises the push-direction search
            ball = np.array([rng.choice([-1, 1]) * (L2 - 0.05), rng.choice([-1, 1]) * (W2 - 0.05)])
        S.append(dict(pos=pos, yaw=rng.uniform(-math.pi, math.pi, 6), vel=rng.normal(0, 0.1, (6, 2)),
                      fallen=rng.random(6) < 0.15, ball_pos=ball, ball_vel=rng.normal(0, 0.3, 2)))
    return S


def stack(S):
    return {k: torch.as_tensor(np.stack([s[k] for s in S]), dtype=torch.bool if k == "fallen" else torch.float64)
            for k in S[0]}


def test_obs_matches_numpy():
    S = random_states(300)
    rng = np.random.default_rng(1)
    prev = rng.integers(0, F.N_ACTIONS, (len(S), 6))
    a_t, c_t = build_obs_t(stack(S), torch.as_tensor(prev))
    for k, s in enumerate(S):
        a, c = build_obs(s, prev[k])
        np.testing.assert_allclose(a_t[k].numpy(), a, atol=2e-5)
        np.testing.assert_allclose(c_t[k].numpy(), c, atol=2e-5)


@pytest.mark.parametrize("team", [0, 1])
def test_scripted_matches_numpy(team):
    S = random_states(2000, seed=team + 7)
    acts = scripted_team_t(stack(S), team).numpy()
    ref = np.stack([scripted.team_actions(s, team) for s in S])
    mism = np.nonzero((acts != ref).any(1))[0]
    # float64 on both sides: only exact angle/distance threshold ties could differ
    assert len(mism) == 0, f"{len(mism)} mismatches, first {mism[:5]}: {acts[mism[:5]]} vs {ref[mism[:5]]}"


def test_random_layout_constraints():
    pts, ball = _random_layout_check(500)
    d = np.linalg.norm(pts[:, :, None, :2] - pts[:, None, :, :2], axis=-1) + np.eye(6) * 9
    assert (d.min((1, 2)) > 0.3).mean() > 0.99
    assert (np.abs(pts[..., 0]) <= L2 - 0.2).all() and (np.abs(pts[..., 1]) <= W2 - 0.2).all()
    assert (np.abs(ball[:, 0]) <= L2 - 0.3).all() and (np.abs(ball[:, 1]) <= 0.8).all()
    assert (np.linalg.norm(pts[..., :2] - ball[:, None], axis=-1).min(1) > 0.2).mean() > 0.99
