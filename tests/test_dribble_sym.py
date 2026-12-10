"""Dribble mirror table (used by the Pass task): ball y in the head-command slot mirrors, the rest is the walk table."""
import torch
from tensordict import TensorDict

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_rl_cfg
from mjlab_microduck.tasks.symmetry import microduck_dribble_symmetry, microduck_vel_symmetry

def test_ball_y_mirrors_and_is_an_involution():
    obs = torch.randn(5, 61)
    td = TensorDict({"actor": obs, "critic": torch.randn(5, 76)}, batch_size=[5])
    m = microduck_dribble_symmetry(None, td, None)[0]["actor"][5:]
    assert torch.allclose(m[:, 51:55], obs[:, 51:55] * torch.tensor([1.0, -1.0, 1.0, 1.0]))  # x, -y, visible, pad
    walk = microduck_vel_symmetry(None, td, None)[0]["actor"][5:]
    assert torch.allclose(m[:, :51], walk[:, :51]) and torch.allclose(m[:, 55:], walk[:, 55:])  # rest = walk table
    mm = microduck_dribble_symmetry(None, TensorDict({"actor": m, "critic": td["critic"]}, batch_size=[5]), None)
    assert torch.allclose(mm[0]["actor"][5:], obs)


def test_dribble_tasks_train_without_symmetry():
    for t in ("Mjlab-Dribble-Flat-MicroDuck", "Mjlab-Dribble4-Flat-MicroDuck", "Mjlab-DribbleDir-Flat-MicroDuck"):
        assert load_rl_cfg(t).algorithm.symmetry_cfg is None, t
