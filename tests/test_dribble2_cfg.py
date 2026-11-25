"""Dribble v2: strict + loose tracking, same total weight, v1 untouched."""
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg


def test_dribble2_strict_plus_loose_tracking():
    v1 = load_env_cfg("Mjlab-Dribble-Flat-MicroDuck").rewards
    v2 = load_env_cfg("Mjlab-Dribble2-Flat-MicroDuck").rewards
    for name in ("track_linear_velocity", "track_angular_velocity"):
        fine, coarse = v2[name], v2[name + "_coarse"]
        assert fine.func is coarse.func is v1[name].func
        assert fine.params["std"] < coarse.params["std"] == v1[name].params["std"]
        assert fine.weight > 0 and coarse.weight > 0
        assert abs(fine.weight + coarse.weight - v1[name].weight) < 1e-9  # same reward mass
    assert v1["track_angular_velocity"].params["std"] > 0.7  # v1 unchanged
    assert "ball_lost" in load_env_cfg("Mjlab-Dribble2-Flat-MicroDuck").terminations
