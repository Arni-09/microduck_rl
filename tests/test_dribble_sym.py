"""Turn-gate + symmetry: ball y mirrors, everything else as dribble4 (turns at final range)."""
import torch
from tensordict import TensorDict

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks.microduck_dribble_env_cfg import CMD_ANG_Z
from mjlab_microduck.tasks.symmetry import microduck_dribble_symmetry, microduck_vel_symmetry

T = "Mjlab-DribbleTurnGateSym-Flat-MicroDuck"


def test_ball_y_mirrors_and_is_an_involution():
    obs = torch.randn(5, 61)
    td = TensorDict({"actor": obs, "critic": torch.randn(5, 76)}, batch_size=[5])
    m = microduck_dribble_symmetry(None, td, None)[0]["actor"][5:]
    assert torch.allclose(m[:, 51:55], obs[:, 51:55] * torch.tensor([1.0, -1.0, 1.0, 1.0]))  # x, -y, visible, pad
    walk = microduck_vel_symmetry(None, td, None)[0]["actor"][5:]
    assert torch.allclose(m[:, :51], walk[:, :51]) and torch.allclose(m[:, 55:], walk[:, 55:])  # rest = walk table
    mm = microduck_dribble_symmetry(None, TensorDict({"actor": m, "critic": td["critic"]}, batch_size=[5]), None)
    assert torch.allclose(mm[0]["actor"][5:], obs)


def test_cfg_is_dribble4_plus_symmetry():
    sym, v4 = load_env_cfg(T), load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck")
    assert {k: (r.func, r.weight, r.params) for k, r in sym.rewards.items()} == \
           {k: (r.func, r.weight, r.params) for k, r in v4.rewards.items()}
    assert sym.curriculum["turn_range"].params["velocity_stages"] == [
        {**v4.curriculum["turn_range"].params["velocity_stages"][-1], "step": 0}]
    assert sym.curriculum["turn_range"].params["velocity_stages"][0]["ang_vel_range"] == CMD_ANG_Z[1]
    s = load_rl_cfg(T).algorithm.symmetry_cfg
    assert s["use_mirror_loss"] and s["data_augmentation_func"].endswith("microduck_dribble_symmetry")
    assert load_rl_cfg("Mjlab-Dribble4-Flat-MicroDuck").algorithm.symmetry_cfg is None
