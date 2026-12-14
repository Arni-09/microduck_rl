"""Mouth-aware (65 -> 15) walkers in the football game (card t_946e6f8b).

The game drives every walker with the legacy 61D obs and reads 14 actions; a walker trained on the
2026-12 model is 65 -> 15. walkers.MlpPolicy runs it behind an adapter (mouth held closed by the
game, its mouth action dropped). Check: a legacy walker extended to 65 -> 15 the way legacy_ckpt.py
does it on load (zero mouth columns, zero mouth action row) must give the SAME 14 actions as the
legacy network, for every obs.
"""
import os

import pytest
import torch

from mjlab_microduck import layout as L
from mjlab_microduck.football import walkers
from mjlab_microduck.legacy_ckpt import extend_actor

AVGVX = walkers.repo_path("ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt")


def _legacy_sd():
    if os.path.exists(AVGVX):
        return torch.load(AVGVX, map_location="cpu", weights_only=False)["actor_state_dict"]
    g = torch.Generator().manual_seed(0)
    sd, dims = {}, (61, 512, 256, 128, 14)
    for k, (i, o) in enumerate(zip(dims[:-1], dims[1:])):
        sd[f"mlp.{2 * k}.weight"] = torch.randn(o, i, generator=g) * 0.1
        sd[f"mlp.{2 * k}.bias"] = torch.randn(o, generator=g) * 0.1
    sd["obs_normalizer._mean"] = torch.randn(1, 61, generator=g)
    sd["obs_normalizer._std"] = torch.rand(1, 61, generator=g) + 0.5
    sd["obs_normalizer._var"] = sd["obs_normalizer._std"] ** 2
    sd["obs_normalizer.count"] = torch.tensor(1000)
    return sd


def _policy(sd, path):
    torch.save({"actor_state_dict": sd}, path)
    return walkers.load_policy(str(path))


def test_mouth_aware_walker_matches_its_legacy_parent(tmp_path):
    sd = _legacy_sd()
    old = _policy(sd, tmp_path / "old.pt")
    new = _policy(extend_actor(sd), tmp_path / "new.pt")
    assert not old.mouth_aware and new.mouth_aware
    assert new.lin[0].in_features == L.OBS_LEN and new.lin[-1].out_features == L.ACTION_LEN
    obs = torch.randn(4, 6, walkers.OBS_DIM)
    a_old, a_new = old(obs), new(obs)
    assert a_new.shape == a_old.shape == (4, 6, walkers.ACT_DIM)
    assert torch.allclose(a_old, a_new, atol=1e-5), (a_old - a_new).abs().max()


def test_adapter_feeds_the_closed_mouth(tmp_path):
    new = _policy(extend_actor(_legacy_sd()), tmp_path / "new.pt")
    m = L.MOUTH_CLOSED - L.MOUTH_HOME
    b = new.obs_base
    assert b[L.OBS["joint_pos"][0] + L.MOUTH] == pytest.approx(m)
    assert b[L.OBS["joint_vel"][0] + L.MOUTH] == 0.0
    assert b[L.OBS["last_action"][0] + L.MOUTH] == pytest.approx(m)
    assert b[L.OBS["mouth"][0]] == pytest.approx(m)
    assert L.MOUTH not in new.act_idx.tolist() and len(new.act_idx) == walkers.ACT_DIM
