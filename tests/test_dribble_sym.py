"""Dribble mirror table (used by the Pass task): ball y in the head-command slot mirrors, the rest is the walk table."""
import torch
from tensordict import TensorDict

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_rl_cfg
from mjlab_microduck import layout
from mjlab_microduck.tasks.symmetry import microduck_dribble_symmetry, microduck_vel_symmetry

def test_ball_y_mirrors_and_is_an_involution():
    lo, hi = layout.OBS["head_pose"]
    obs = torch.randn(5, layout.OBS_LEN)
    td = TensorDict({"actor": obs, "critic": torch.randn(5, 80)}, batch_size=[5])
    m = microduck_dribble_symmetry(None, td, None)[0]["actor"][5:]
    assert torch.allclose(m[:, lo:hi], obs[:, lo:hi] * torch.tensor([1.0, -1.0, 1.0, 1.0]))  # x, -y, visible, pad
    walk = microduck_vel_symmetry(None, td, None)[0]["actor"][5:]
    assert torch.allclose(m[:, :lo], walk[:, :lo]) and torch.allclose(m[:, hi:], walk[:, hi:])  # rest = walk table
    mm = microduck_dribble_symmetry(None, TensorDict({"actor": m, "critic": td["critic"]}, batch_size=[5]), None)
    assert torch.allclose(mm[0]["actor"][5:], obs)


def test_dribble_tasks_train_without_symmetry():
    for t in ("Mjlab-Dribble-Flat-MicroDuck", "Mjlab-Dribble4-Flat-MicroDuck", "Mjlab-DribbleDir-Flat-MicroDuck"):
        assert load_rl_cfg(t).algorithm.symmetry_cfg is None, t
