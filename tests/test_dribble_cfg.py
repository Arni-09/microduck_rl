"""Cfg invariants for the Dribble task. CPU only: builds cfgs and compiles the
MuJoCo model, never steps an env."""
import math

import mujoco
import numpy as np

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab_microduck.robot.microduck_constants import get_standup_spec
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_dribble_env_cfg as dc

SCENE_XML = "src/mjlab_microduck/robot/microduck/scene.xml"


def test_env_builds_train_and_play():
    assert dc.make_microduck_dribble_env_cfg() is not None
    assert dc.make_microduck_dribble_env_cfg(play=True) is not None


def test_obs_slots_keep_the_family_layout():
    cfg = dc.make_microduck_dribble_env_cfg()
    actor = list(cfg.observations["actor"].terms)
    critic = list(cfg.observations["critic"].terms)
    # Command block stays last and in order: twist, head(4)=ball, body(6)=zeros, mouth(1) (layout.py).
    assert actor[-4:] == ["command", "head_command", "body_command", "mouth_command"]
    assert cfg.observations["actor"].terms["head_command"].func is microduck_mdp.dribble_ball_obs
    assert cfg.observations["actor"].terms["body_command"].params == {"dim": 6}
    assert cfg.observations["actor"].terms["head_command"].delay_max_lag >= 1
    assert critic.index("head_command") + 1 == critic.index("body_command")
    assert cfg.observations["critic"].terms["body_command"].scale == dc.CRITIC_BALL_SCALE


def test_rewards_positive_and_termination_is_failure():
    cfg = dc.make_microduck_dribble_env_cfg()
    for name in ("ball_proximity", "ball_velocity", "ball_visible"):
        assert cfg.rewards[name].weight > 0
    assert cfg.terminations["ball_lost"].time_out is False
    assert "body_pose_tracking" not in cfg.rewards


def test_event_order_ball_after_robot_perception_after_ball():
    events = list(dc.make_microduck_dribble_env_cfg().events)
    assert events.index("reset_base") < events.index("reset_ball") < events.index("reset_dribble_perception")


def test_head_target_is_fixed_and_not_curriculum_driven():
    cfg = dc.make_microduck_dribble_env_cfg()
    assert cfg.commands["head_pose"].ranges == tuple((v, v) for v in dc.HEAD_LOOK_DOWN)
    assert "head_pose_range" not in cfg.curriculum


def test_warm_start_collapses_inherited_curricula():
    if not dc.WARM_START:
        return
    cfg = dc.make_microduck_dribble_env_cfg()
    for term in cfg.curriculum.values():
        for v in term.params.values():
            if isinstance(v, list) and v and all(isinstance(s, dict) and "step" in s for s in v):
                assert len(v) == 1 and v[0]["step"] == 0


def test_robot_model_has_forward_camera_site():
    m = get_standup_spec().compile()
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "head_camera") >= 0


def _ball_in_view(neck, head, ball_xy, vfov=62.0, hfov=37.0):
    m = mujoco.MjModel.from_xml_path(SCENE_XML)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("STAND").id)
    d.qpos[m.jnt_qposadr[m.joint("neck_pitch").id]] += neck
    d.qpos[m.jnt_qposadr[m.joint("head_pitch").id]] += head
    mujoco.mj_forward(m, d)
    s = m.site("head_camera").id
    c = d.site_xmat[s].reshape(3, 3).T @ (np.array([*ball_xy, 0.035]) - d.site_xpos[s])
    return c[0] > 0 and math.degrees(math.atan2(abs(c[2]), c[0])) < vfov / 2 \
        and math.degrees(math.atan2(abs(c[1]), c[0])) < hfov / 2


def test_camera_needs_look_down_to_see_the_ball():
    """The premise of HEAD_LOOK_DOWN (see the cfg docstring)."""
    neck, head = dc.HEAD_LOOK_DOWN[:2]
    assert not _ball_in_view(0.0, 0.0, dc.BALL_TARGET)      # HOME head: ball at the feet unseen
    assert _ball_in_view(neck, head, dc.BALL_TARGET)         # look-down: seen
