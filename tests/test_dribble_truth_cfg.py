"""Dribble with the true ball position: only the actor's ball input and the camera reward differ from dribble4 (turn-gate)."""
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp


def test_only_perception_differs_from_turngate():
    v4, t = load_env_cfg("Mjlab-Dribble4-Flat-MicroDuck"), load_env_cfg("Mjlab-DribbleTruth-Flat-MicroDuck")
    head = t.observations["actor"].terms["head_command"]
    assert head.func is mdp.dribble_ball_obs_truth and not head.delay_max_lag and head.noise is None
    assert set(v4.rewards) - set(t.rewards) == {"ball_visible"} and set(t.rewards) <= set(v4.rewards)
    for k in t.rewards:
        assert t.rewards[k].weight == v4.rewards[k].weight and t.rewards[k].func is v4.rewards[k].func
    assert t.rewards["ball_proximity"].params == v4.rewards["ball_proximity"].params
    assert t.curriculum["turn_range"].params == v4.curriculum["turn_range"].params  # same turn schedule
