"""Dribble toward a world direction: BallDirectionCommand math + cfg."""
import math
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp


def _cmd(target, heading, speed, standing=False):
    c = mdp.BallDirectionCommand.__new__(mdp.BallDirectionCommand)
    n = len(target)
    c._target_heading_w, c._speed = torch.tensor(target), torch.tensor(speed)
    c.is_standing_env = torch.tensor([standing] * n)
    c.vel_command_b = torch.zeros(n, 3)
    c.cfg = SimpleNamespace(heading_clip=1.0)
    object.__setattr__(c, "robot", SimpleNamespace(data=SimpleNamespace(heading_w=torch.tensor(heading))))
    c._update_command()
    return c.vel_command_b


def test_command():
    # ahead / 45° left / behind / heading wraps across ±π
    v = _cmd([0.0, math.pi / 4, math.pi, -3.0], [0.0, 0.0, 0.0, 3.0], [0.2, 0.2, 0.2, 0.2])
    assert torch.allclose(v[0], torch.tensor([0.2, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(v[1], torch.tensor([0.1, 0.1, math.pi / 4]), atol=1e-6)   # 0.2·cos45 along 45°
    assert torch.allclose(v[2, :2], torch.zeros(2), atol=1e-6) and abs(v[2, 2]) == 1.0  # turn first, clipped
    assert v[3, 2] > 0 and abs(v[3, 2] - (2 * math.pi - 6.0)) < 1e-5                   # shortest way round
    assert torch.allclose(_cmd([1.0], [0.0], [0.2], standing=True), torch.zeros(1, 3))   # standing: all zero


def test_cfg():
    h, d = load_env_cfg("Mjlab-DribbleHead-Flat-MicroDuck"), load_env_cfg("Mjlab-DribbleDir-Flat-MicroDuck")
    assert isinstance(d.commands["twist"], mdp.BallDirectionCommandCfg)
    assert "turn_range" not in d.curriculum and "direction_range" in d.curriculum
    stages = d.curriculum["direction_range"].params["stages"]
    assert [s["max_offset"] for s in stages] == sorted(s["max_offset"] for s in stages) and stages[-1]["max_offset"] == math.pi
    assert d.terminations["ball_lost"].params["max_dist"] > h.terminations["ball_lost"].params["max_dist"]
    assert set(d.rewards) == set(h.rewards)  # same reward terms, new meaning of the command
    assert load_env_cfg("Mjlab-DribbleDir-Flat-MicroDuck", play=True).commands["twist"].max_offset == math.pi
