"""Football game configuration: team size (1v1/2v2/3v3), pitch geometry, pluggable walkers.

The GPU game layer must match the numpy reference for every team size, and the
default game must stay exactly the bare-agent game (62/99-D obs, same formation)."""

import math
import os

import numpy as np
import pytest
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import scripted, walkers
from mjlab_microduck.football.gpu_env import build_obs_t, random_layout_t, scripted_team_t
from mjlab_microduck.football.obs import actor_dim, build_obs, critic_dim
from mjlab_microduck.football.policy import ActorCritic

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _states(n, npt, pitch, seed):
    rng = np.random.default_rng(seed)
    L2, W2 = pitch.L2, pitch.W2
    S = []
    for k in range(n):
        m = 2 * npt
        pos = np.stack([rng.uniform(-L2, L2, m), rng.uniform(-W2, W2, m)], 1)
        if k % 4 == 0:
            pos = rng.normal(0, 0.15, (m, 2)) + rng.uniform(-1, 1, 2)
        ball = np.array([rng.uniform(-L2, L2), rng.uniform(-W2, W2)])
        if k % 5 == 0:
            ball = np.array([rng.choice([-1, 1]) * (L2 - 0.05), rng.choice([-1, 1]) * (W2 - 0.05)])
        S.append(dict(pos=pos, yaw=rng.uniform(-math.pi, math.pi, m), vel=rng.normal(0, 0.1, (m, 2)),
                      fallen=rng.random(m) < 0.15, ball_pos=ball, ball_vel=rng.normal(0, 0.3, 2)))
    return S


def _stack(S):
    return {k: torch.as_tensor(np.stack([s[k] for s in S]), dtype=torch.bool if k == "fallen" else torch.float64)
            for k in S[0]}


def test_default_game_dims_unchanged():
    assert actor_dim() == actor_dim(3) == 62 and critic_dim() == 99   # model_1250 & co. load
    assert F.kickoff_formation() == F.KICKOFF_FORMATION
    net = ActorCritic()
    assert net.actor[0].in_features == 62 and net.critic[0].in_features == 99


@pytest.mark.parametrize("npt", [1, 2, 3])
@pytest.mark.parametrize("pitch", [F.DEFAULT_PITCH, F.Pitch(length=4.0, width=2.6, goal_w=0.8)])
def test_gpu_layer_matches_numpy_any_team_size(npt, pitch):
    S = _states(300, npt, pitch, seed=npt)
    prev = np.random.default_rng(5).integers(0, F.N_ACTIONS, (len(S), 2 * npt))
    a_t, c_t = build_obs_t(_stack(S), torch.as_tensor(prev), pitch)
    assert a_t.shape[-1] == actor_dim(npt) and c_t.shape[-1] == critic_dim(npt)
    for team in (0, 1):
        acts = scripted_team_t(_stack(S), team, pitch).numpy()
        assert acts.shape == (len(S), npt)
        ref = np.stack([scripted.team_actions(s, team, npt, pitch) for s in S])
        assert (acts == ref).all(), np.nonzero((acts != ref).any(1))[0][:5]
    for k, s in enumerate(S[:60]):
        a, c = build_obs(s, prev[k], npt, pitch)
        np.testing.assert_allclose(a_t[k].numpy(), a, atol=2e-5)
        np.testing.assert_allclose(c_t[k].numpy(), c, atol=2e-5)


def test_pitch_goal_and_layout():
    p = F.Pitch(length=4.0, width=2.6, goal_w=0.8)
    assert F.goal_scored(2.0 + F.BALL_R + 0.01, 0.35, p) == 1
    assert F.goal_scored(1.5 + F.BALL_R + 0.01, 0.0, p) == 0          # the default goal line is inside this pitch
    assert F.goal_scored(-2.0 - F.BALL_R - 0.01, -0.35, p) == -1
    g = torch.Generator()
    g.manual_seed(0)
    pts, ball = random_layout_t(200, g, "cpu", n=4, pitch=p)
    assert pts.shape == (200, 4, 3)
    assert (pts[..., 0].abs() <= p.L2 - 0.2).all() and (pts[..., 1].abs() <= p.W2 - 0.2).all()
    assert (ball[:, 1].abs() <= p.W2 - 0.2).all()
    form = np.array(F.kickoff_formation(3, p))
    np.testing.assert_allclose(form[:, 0], np.array(F.KICKOFF_FORMATION)[:, 0] * 4.0 / 3.0)


def test_walker_registry_paths_are_repo_relative():
    for spec in walkers.WALKERS.values():
        assert not os.path.isabs(spec.walk)
        assert spec.getup is None or not os.path.isabs(spec.getup)
    assert walkers.resolve_walker("velstand").getup is None          # velstand recovers by itself
    assert walkers.resolve_walker("avgvx").getup is not None
    assert walkers.resolve_walker("some/dir/policy.onnx").walk == "some/dir/policy.onnx"


def _need(*paths):
    missing = [p for p in paths if not os.path.exists(os.path.join(REPO, p))]
    return pytest.mark.skipif(bool(missing), reason=f"local artifacts missing: {missing}")


@_need("ckpts/walk-38250/model_38250.pt", "ckpts/walk-38250/walk-38250.onnx")
def test_rsl_rl_checkpoint_loader_matches_exported_onnx():
    """The .pt loader applies the obs normalizer like rsl_rl (std + 1e-2): checked against
    the ONNX scripts/export.py made from the same checkpoint (normalizer baked in)."""
    import onnxruntime as ort
    p = walkers.load_policy("ckpts/walk-38250/model_38250.pt")
    sess = ort.InferenceSession(os.path.join(REPO, "ckpts/walk-38250/walk-38250.onnx"))
    x = torch.as_tensor(np.random.default_rng(0).normal(size=(64, 61)), dtype=torch.float32) * 0.5
    ref = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 1].numpy()})[0] for i in range(64)])
    np.testing.assert_allclose(p(x).numpy(), ref, atol=1e-4)


@_need("ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt", "ckpts/pollen-stand/model_9750.pt")
def test_registered_walkers_are_legacy_61_to_14():
    for name in ("avgvx",):
        spec = walkers.WALKERS[name]
        for path in (spec.walk, spec.getup):
            p = walkers.load_policy(path)
            assert p.lin[0].in_features == 61 and p.lin[-1].out_features == 14
