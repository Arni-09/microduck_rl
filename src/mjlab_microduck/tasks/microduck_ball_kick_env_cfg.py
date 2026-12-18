"""Microduck BallKick task — kick a ball forward with one foot (KICK_FOOT flag).

Episodic policy: the robot starts STANDING (HOME pose + noise) with a 70mm /
15g ball sitting just in front of its kicking foot (KICK_FOOT below — train a
right-footed and a left-footed policy as two separate runs). The goal is to
kick the ball forward (robot's heading at reset) at BALL_TARGET_SPEED while
keeping balance and staying robust to external pushes, then settle back into
a clean stand.

Key design decisions:
  - The policy is BLIND to the ball (no ball obs in the actor): the real robot
    has no ball sensing — the operator aims the robot at the ball. Robustness
    to placement error comes from ±2cm ball-position DR at reset instead. The
    CRITIC does see ball pos/vel (asymmetric actor-critic) so the value
    function can anticipate the kick payoff.
  - No phase command: the kick reward is available from t=0 and an earlier
    kick collects more ball-rolling reward, so the policy kicks immediately.
    At deployment: hard ONNX swap to this policy (à la jump/ground-pick), it
    kicks, then auto-swap back after ~2s.
  - Right-foot kick is enforced geometrically + economically: the ball spawns
    at the right toe, and an always-on LEFT-foot-grounded reward makes the
    left leg the support leg (lifting it costs reward every step; anti-hop).
  - Kick reward is LINEAR in ball forward speed (clamped at 5 m/s), not a
    saturating tanh — "as hard as possible" needs gradient at high speeds.
  - Obs layout is the unified 61D actor layout (twist + zero-padded head/body
    command slots) so the runtime can hard-swap ONNX files with one buffer.

DR / noise / regularization: velocity-parity, copied from the standup env
(which is itself matched to velocity — the recipe with proven transfer).
Task reward mass ~10 ≈ velocity's ~11, so the shared regularizer weights act
at the same relative strength.
"""

import dataclasses
import math
import os
from copy import deepcopy

# ── Kicking foot: "right" or "left" ───────────────────────────────────────────
# Flips the ball spawn side and the support-foot (anti-hop) sensor. Everything
# else is left/right symmetric (HOME pose has mirrored signs). Train the two
# policies as separate runs — wandb experiment/run name follows this flag.
KICK_FOOT = "right"
assert KICK_FOOT in ("right", "left")

# Symmetry — must stay OFF: the kick task is inherently one-footed.
ENABLE_SYMMETRY = False

# ── Domain randomisation (matched to velocity / standup) ─────────────────────
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True
ENABLE_KP_RANDOMIZATION              = False
ENABLE_KD_RANDOMIZATION              = False
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
ENABLE_ARMATURE_RANDOMIZATION        = True
ENABLE_VELOCITY_PUSHES               = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

# ── Ranges (matched to velocity / standup) ───────────────────────────────────
COM_RANDOMIZATION_RANGE             = 0.003           # ramped to 0.015 via curriculum
HEAD_COM_RANDOMIZATION_RANGE        = 0.003           # ramped to 0.01 via curriculum
MASS_INERTIA_RANDOMIZATION_RANGE    = (0.95, 1.05)
ARMATURE_RANDOMIZATION_RANGE        = (0.9, 1.1)
JOINT_FRICTION_RANDOMIZATION_RANGE  = (0.9, 1.1)
ENCODER_BIAS_RANGE                  = (-0.015, 0.015)
KP_RANDOMIZATION_RANGE              = (0.85, 1.15)    # unused (kp DR off)
KD_RANDOMIZATION_RANGE              = (0.9, 1.1)      # unused (kd DR off)
VELOCITY_PUSH_INTERVAL_S            = (3.0, 6.0)
VELOCITY_PUSH_RANGE                 = (-0.3, 0.3)     # ramped in via push curriculum
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0

# ── Task constants ────────────────────────────────────────────────────────────
# Long enough for kick + several seconds of ball-rolling reward + settle-back.
EPISODE_LENGTH_S = 5.0

# 70mm-diameter / 15g ball (see ball.xml).
BALL_RADIUS = 0.035
# Nominal ball-center offset in the robot's yaw frame. Measured at HOME: foot
# centers at (0, ±0.042), toe tip x≈0.034. With radius 0.035 and ±0.015 noise
# the ball's rear surface is at worst x=0.040 → always ≥6mm clear of the toe.
# (0.08 ± 0.02 allowed spawn-penetration with the toe: the solver ejected the
# ball at reset — free "kick" reward with no kick.)
# The lateral sign follows the kicking foot (right = -y, left = +y).
BALL_OFFSET_X     = 0.09
BALL_OFFSET_ABS_Y = 0.042
# Uniform ± placement noise per axis. This is the DR that makes the BLIND
# policy's swing robust to real-world aiming error.
BALL_POS_NOISE_XY = 0.015

# Target kick speed (m/s). History: linear reward capped at 5 m/s (kicked far
# too hard) → target 1.0 (the 2026-09 deployed kicks: ball peak 1.35 m/s, ~5 m
# roll, bang-bang legs) → 0.5 (2026-12, K-1: "they don't need to kick that hard";
# measured 0.6 m/s / 2.3 m — "a little too soft" on the DVT) → 0.8 (K-2, aiming at 0.9).
#
# Why the ball overshoots the target: the capped reward pays every step the ball
# rolls at ≥ target, and the 15 g ball decelerates only ~0.18 m/s², so a harder
# kick buys more steps at the cap. At the optimum, d(return)/d(kick speed) = 0:
#     KICK_W · (time below target) = OVERSHOOT_W · (time above target)
# so the ball stays above target for a fraction KICK_W / (KICK_W + OVERSHOOT_W) of
# the post-kick episode. 12 / 4 (target 1.0) put it ~3 s above → peak ≈ target +
# 0.5 m/s, as measured. A 1:2 ratio puts it ~1.5 s above; measured at target 0.5:
# peak 0.6 m/s (the ball decelerates faster than the 0.18 m/s² estimate at low speed).
# The at-target payoff (KICK_W · target = 12/step) is kept from the 1.0 recipe.
BALL_TARGET_SPEED = 0.8
BALL_KICK_WEIGHT = 12.0 / BALL_TARGET_SPEED
BALL_OVERSHOOT_WEIGHT = -2.0 * BALL_KICK_WEIGHT

# ── Smoothness (K-1, 2026-12): the deployed kicks were harsh (leg |Δaction| ~1.5
# rad per 20 ms step, kick leg 10-12 rad/s, trunk |ω| 4-6 rad/s). Fine-tuned from
# the deployed kicks, so these act from step 0 (the skill already exists).
LEG_JOINT_VEL_WEIGHT  = -0.01   # Σ q̇² over the 10 leg joints
BODY_ANG_VEL_WEIGHT   = -0.2    # was -0.05
ACTION_RATE_FINAL     = -1.5    # was -1.0 (velocity's ramp end)

# ── Head start (K-1): kicks are triggered from a walk with the head wherever the
# head command left it, and the deployed kicks did odd things away from HOME (hit
# 63% instead of 100%). The episode starts with the neck/head offset from HOME by
# U(±range) [rad] (neck_pitch, head_pitch, head_yaw, head_roll) in HEAD_START_PROB
# of the envs; the neck pose reward brings it home, the neck speed penalty slowly.
# Same ranges as scripts/kick_bench.py --head random.
HEAD_START_RANGE = (0.6, 0.6, 1.5, 0.25)
HEAD_START_PROB  = 0.75
NECK_JOINT_VEL_WEIGHT = -0.02

# Trunk standing height (measured natural equilibrium at HOME — see standup env).
STAND_Z = 0.115

from mjlab_microduck import layout as _layout
_LEG_JOINTS  = list(_layout.LEGS)  # servo view, layout.py
_NECK_JOINTS = list(_layout.NECK)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_BALL_CFG,
    MICRODUCK_STANDUP_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import HEAD_BODY_NAMES
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


def make_microduck_ball_kick_env_cfg(
    play: bool = False,
    kick_foot: str | None = None,
) -> ManagerBasedRlEnvCfg:
    """Create the Microduck BallKick environment configuration.

    ``kick_foot`` overrides the module-level KICK_FOOT flag (used by tests);
    normal training just sets the flag at the top of this file.
    """
    kick_foot = kick_foot or KICK_FOOT
    assert kick_foot in ("right", "left")
    support_foot = "left" if kick_foot == "right" else "right"

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    # Support-foot sensor: the non-kicking foot must stay planted through the kick.
    support_foot_ground_cfg = ContactSensorCfg(
        name="support_foot_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=rf"^{support_foot}_foot_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_frictions_geom_names = ("left_foot_collision", "right_foot_collision")

    # ── Base config ───────────────────────────────────────────────────────────
    cfg = make_velocity_env_cfg()

    # Full-collision robot (same spec as standup/ground-pick): the ball must be
    # able to contact the whole leg, not just the foot pads of the walk model.
    # Robot MUST stay the first entity (set_random_ground_state and the base
    # reset events write robot root state at qpos[:, 0:7]).
    cfg.scene.entities = {
        "robot": MICRODUCK_STANDUP_ROBOT_CFG,
        "ball":  MICRODUCK_BALL_CFG,
    }
    cfg.scene.sensors = (feet_ground_cfg, support_foot_ground_cfg, self_collision_cfg)
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S

    # Extra contact headroom for the ball (ball-terrain + ball-robot contacts
    # on top of the full-collision robot's budget).
    cfg.sim.nconmax = 50

    # ── Actions ───────────────────────────────────────────────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: drop walking-specific terms ──────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",           # gait-conditioned; replaced by pose_target_match below
        "soft_landing",   # velocity removes it
    ]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # ── Rewards: kick objective — TARGET speed, not max speed ────────────────
    # Two-sided landscape around BALL_TARGET_SPEED (see the constants at the top
    # for why the weight RATIO sets how far the ball overshoots):
    #   • ball_forward_velocity, linear and CAPPED at the target: dense
    #     bootstrap gradient from the first touch, at-target payoff 12/step.
    #   • ball_speed_overshoot_penalty: each m/s above target costs every step
    #     it persists. The cap alone does NOT tame the kick — a harder kick keeps
    #     the ball at the cap for more steps.
    # Not kicking forfeits ~12/step for the whole episode, so even the steep
    # overshoot side keeps "kick a bit hard" far better than "don't kick".
    cfg.rewards["ball_forward_velocity"] = RewardTermCfg(
        func=microduck_mdp.ball_forward_velocity,
        weight=BALL_KICK_WEIGHT,
        params={"asset_name": "ball", "max_speed": BALL_TARGET_SPEED},
    )
    cfg.rewards["ball_speed_overshoot"] = RewardTermCfg(
        func=microduck_mdp.ball_speed_overshoot_penalty,
        weight=BALL_OVERSHOOT_WEIGHT,
        params={"asset_name": "ball", "target_speed": BALL_TARGET_SPEED},
    )

    # Support foot: binary +1 while the non-kicking foot touches the ground.
    # Always-on anti-hop — swinging the kicking leg is free, lifting the
    # support foot costs this every step. Also suppresses walking/dribbling
    # exploits (any gait loses this reward half the time).
    cfg.rewards["support_foot_grounded"] = RewardTermCfg(
        func=microduck_mdp.single_foot_grounded_reward,
        weight=2.0,
        params={"sensor_name": support_foot_ground_cfg.name},
    )

    # ── Rewards: stand cleanly before/after the kick ──────────────────────────
    # Legs at HOME. std=0.5 is deliberately loose: the kick itself is a big
    # transient leg deviation and must stay affordable.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=2.0,
        params={
            "std": 0.5,
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,   # HOME = standing
        },
    )

    # Neck/head at HOME (no head command in this task; tighter std — the head
    # takes no part in the kick).
    cfg.rewards["pose_stand_neck"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=1.0,
        params={
            "std": 0.3,
            "joint_indices": _NECK_JOINTS,
            "target_overrides": None,
        },
    )

    # Upright — velocity's exact recipe (weight 2.0, std²=0.05).
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    # Trunk at standing height — discourages crouching/squatting as a kick prep.
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=microduck_mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std":           0.04,
            "target_height": STAND_Z,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # ── Sim2real regularisers — velocity parity (see standup env rationale) ──
    cfg.rewards["action_rate_l2"].weight = -0.1  # stage-0; curriculum ramps to -1.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = BODY_ANG_VEL_WEIGHT
    cfg.rewards["angular_momentum"].weight = -0.02

    # K-1 smoothness: a slower swing (leg joint speed) and a head that returns
    # home slowly from a non-HOME start (a 38%-of-mass head whipped home is what
    # unbalanced the deployed kicks).
    cfg.rewards["leg_joint_vel_l2"] = RewardTermCfg(
        func=microduck_mdp.leg_joint_vel_l2, weight=LEG_JOINT_VEL_WEIGHT,
    )
    cfg.rewards["neck_joint_vel_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_vel_l2, weight=NECK_JOINT_VEL_WEIGHT,
    )

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # ── Observations (unified 61D actor layout, ball-blind) ───────────────────
    del cfg.observations["actor"].terms["base_lin_vel"]

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    # No terrain-height sensor in this env (flat only) — drop the base
    # template's sensor-backed terms, like standup/ground-pick do.
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    gravity_term_name = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    # IMU obs delay — match velocity's 2026-07 audit values.
    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    # Obs noise — matched to the velocity env.
    cfg.observations["actor"].terms["base_ang_vel"].noise    = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise       = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise       = Unoise(n_min=-0.25, n_max=0.25)

    # IMU mounting-misalignment DR (obs-level, actor only).
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term_name]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # 1-ctrl-step lag on joint_vel (Dynamixel moving-average, see velocity env).
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Deepcopy joint_pos/joint_vel per group so the encoder-bias `biased` flag
    # below applies to the actor only.
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # Command obs slots — unified layout parity: [twist(3), head(4), body(6)],
    # head/body zero-padded (no head/body pose control in this task).
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    # Mouth command: obs slot LAST in the command block (65-D layout, layout.py) + tracking reward.
    microduck_mdp.add_mouth_command(cfg)

    # CRITIC-ONLY ball state (asymmetric actor-critic): the actor stays blind
    # to the ball (no ball sensing on the real robot), the critic uses it to
    # predict the kick payoff.
    cfg.observations["critic"].terms["ball_position"] = ObservationTermCfg(
        func=microduck_mdp.ball_pos_in_base, params={"asset_name": "ball"},
    )
    cfg.observations["critic"].terms["ball_velocity"] = ObservationTermCfg(
        func=microduck_mdp.ball_vel_in_base, params={"asset_name": "ball"},
    )

    # ── Command: tiny noise around zero (obs-shape parity only) ───────────────
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs  = 0.0
    command.heading_command   = False
    command.ranges.heading    = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.05, 0.05)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Terminations ──────────────────────────────────────────────────────────
    # fell_over KEPT (robot starts standing and must stay up through the kick).
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
    )

    # ── Events ────────────────────────────────────────────────────────────────
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )

    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # match velocity

    # Joint noise on the standing start: deployment hands off from the walk /
    # velstand policy, whose settled stand won't match HOME exactly.
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

    # Standing-only start (reuses the standup env's ground-state machinery for
    # the noisy upright spawn: random yaw ± tilt noise, z near equilibrium).
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob":   0.0,
            "face_up_prob":     0.0,
            "sitting_prob":     0.0,
            "standing_prob":    1.0,
            "sitting_tilt_max": math.radians(5),  # ±5° pitch/roll on the stand
            "standing_z_min":   0.11,
            "standing_z_max":   0.12,
        },
    )

    # Neck/head start away from HOME (after reset_robot_joints, which it
    # overrides on the neck only).
    cfg.events["head_start"] = EventTermCfg(
        func=microduck_mdp.randomize_neck_start,
        mode="reset",
        params={"offset_range": HEAD_START_RANGE, "prob": HEAD_START_PROB},
    )

    # Ball placement — MUST come after set_ground_state (events run in dict
    # insertion order; the ball position derives from the final robot pose).
    # Also stores the per-env kick direction (robot heading at reset).
    ball_offset_y = -BALL_OFFSET_ABS_Y if kick_foot == "right" else BALL_OFFSET_ABS_Y
    cfg.events["reset_ball"] = EventTermCfg(
        func=microduck_mdp.reset_ball_in_front_of_foot,
        mode="reset",
        params={
            "offset":      (BALL_OFFSET_X, ball_offset_y),
            "noise_xy":    BALL_POS_NOISE_XY,
            "ball_radius": BALL_RADIUS,
            "asset_name":  "ball",
        },
    )

    if ENABLE_VELOCITY_PUSHES:
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=interval,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": VELOCITY_PUSH_RANGE,
                },
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    # ── Terrain: flat only (a ball on rough terrain is a different task) ──────
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # ── Curriculum ────────────────────────────────────────────────────────────
    del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # action_rate ramp — velocity's exact stages (-0.1 → -1.0 by iter 1500).
    # NOTE: the kick is a fast one-shot swing; if the converged kick is too
    # weak, softening the ramp end (-1.0 → -0.6) is the first knob to try
    # (motion-blocker vs dynamic-task tradeoff, see standup regularization notes).
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "action_rate_l2",
            "weight_stages": [
                {"step": 0,          "weight": -0.1},
                {"step": 500 * 24,   "weight": -0.2},
                {"step": 750 * 24,   "weight": -0.4},
                {"step": 1000 * 24,  "weight": -0.6},
                {"step": 1250 * 24,  "weight": -0.8},
                {"step": 1500 * 24,  "weight": -1.0},
                {"step": 1750 * 24,  "weight": ACTION_RATE_FINAL},
            ],
        },
    )

    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                    {"step": 1500 * 24, "range": 0.015},
                ],
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                ],
            },
        )

    if ENABLE_VELOCITY_PUSHES:
        # Ramp pushes in AFTER the kick skill starts forming: a full-strength
        # shove during the one-legged strike phase at iter 0 would tax the
        # discovery of the swing itself (same timing lesson as standup).
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0,         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
                    {"step": 500 * 24,  "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                    {"step": 1000 * 24, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
                ],
            },
        )

    return cfg


# ── BallKickSee: the kick knows where the ball is ──────────────────────────────
# Why: the blind kick misses when the ball is >~1.5 cm off its spot (exam 2026-11-25: 3 cm sideways →
# 20–30° off), and a scripted walker line-up only gets to ~2.8 cm. So the kick gets a noisy estimate of
# the ball's offset from its spot (taken at reset, held: at the feet the ball is below the camera's view)
# and trains on wider placement. Warm start from Pollen's ball_kick_right@2000.
#   - Obs: head-command slot ← [dx, dy, 0, 0]. That slot was always zero for Pollen's kick → normalizer
#     std 0 (eps 0.01) and untrained input weights; SEE_OBS_SCALE keeps ±4 cm at ~±1 after normalizing.
#   - Placement: nominal x shifted to 0.105 so the toe never starts inside the ball (rear surface ≥
#     0.08−0.035 = 0.045 > toe 0.034); width ramps (0.015, 0.02) → (0.025, 0.04) over 500 it.
#   - The kick's own schedules are pinned to their final stage (Pollen's policy is past them).
WARM_START = os.environ.get(microduck_mdp.WARM_START_ENV, "") not in ("", "0")
SEE_NOMINAL = (0.105, -0.042)
SEE_NOISE_STAGES = [(0, (0.015, 0.02)), (250, (0.025, 0.03)), (500, (0.025, 0.04))]  # (iteration, ± x, y)
SEE_EST_STD = 0.01     # m, per axis (monocular ground-plane estimate at ~0.3 m)
SEE_OBS_SCALE = 0.25


# Pre-K-1 kick recipe, pinned for BallKickSee / BallKickAim (2026-12 upstream merge). Pollen's base kick moved to
# K-1/K-2 (ball target 1.0 -> 0.8 m/s with a 2x overshoot penalty, leg/neck joint-velocity costs, body_ang_vel
# -0.05 -> -0.2, action_rate final -1.0 -> -1.5, random neck start). Our kick tasks keep the recipe kick B
# (kick-aim-walkstart-from-kicksee499-s1@999) was trained under, so the task ids keep their meaning across the
# robot-model change; adopting K-2 is a separate, named experiment (kick-aim v2).
PRE_K1_BALL_TARGET_SPEED = 1.0
PRE_K1_KICK_WEIGHT, PRE_K1_OVERSHOOT_WEIGHT = 12.0, -4.0
PRE_K1_BODY_ANG_VEL_WEIGHT = -0.05
PRE_K1_ACTION_RATE_FINAL = -1.0


def _pin_pre_k1_kick(cfg: ManagerBasedRlEnvCfg) -> None:
    r = cfg.rewards
    r["ball_forward_velocity"].weight = PRE_K1_KICK_WEIGHT
    r["ball_forward_velocity"].params = {**r["ball_forward_velocity"].params, "max_speed": PRE_K1_BALL_TARGET_SPEED}
    r["ball_speed_overshoot"].weight = PRE_K1_OVERSHOOT_WEIGHT
    r["ball_speed_overshoot"].params = {**r["ball_speed_overshoot"].params, "target_speed": PRE_K1_BALL_TARGET_SPEED}
    r["body_ang_vel"].weight = PRE_K1_BODY_ANG_VEL_WEIGHT
    r.pop("leg_joint_vel_l2", None)
    r.pop("neck_joint_vel_l2", None)
    cfg.events.pop("head_start", None)
    ar = cfg.curriculum.get("action_rate_weight")
    if ar is not None:
        ar.params["weight_stages"] = [s for s in ar.params["weight_stages"] if s["weight"] >= PRE_K1_ACTION_RATE_FINAL]


def make_microduck_ball_kick_see_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final
    cfg = make_microduck_ball_kick_env_cfg(play=play, kick_foot="right")
    _pin_pre_k1_kick(cfg)  # before the warm-start collapse, so it lands on the old final stages
    if WARM_START and not play:
        _collapse_curricula_to_final(cfg)
    rb = cfg.events["reset_ball"].params
    rb["offset"], rb["noise_xy"] = SEE_NOMINAL, (SEE_NOISE_STAGES[-1][1] if play else SEE_NOISE_STAGES[0][1])
    cfg.events["kick_ball_estimate"] = EventTermCfg(  # after reset_ball (dict order)
        func=microduck_mdp.kick_ball_estimate_reset, mode="reset",
        params={"nominal": SEE_NOMINAL, "noise_std": SEE_EST_STD},
    )
    cfg.observations["actor"].terms["head_command"] = ObservationTermCfg(
        func=microduck_mdp.kick_ball_estimate_obs, scale=SEE_OBS_SCALE,
    )
    if not play:
        cfg.curriculum["ball_placement"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={"event_name": "reset_ball", "param_stages": [
                {"step": it * 24, "params": {"noise_xy": n}} for it, n in SEE_NOISE_STAGES]},
        )
    return cfg


# ── BallKickAim: aimed kick that forgives where the ball is and how the walker handed over ─────────────
# Why (pass rally 2026-12-04, kick exam 2026-12-08): passing takes ~20 s per pass because the line-up must put the
# ball within ~1.5 cm of the kick spot (the walker's dead zone makes that slow); kick-see@499 still kicks the ball
# toward its offset (−4 cm sideways → −33°, +4 cm → +17°, ±6° scatter centred) because ball_forward_velocity pays the
# capped FORWARD component, so a 30° miss earned full pay; and ~1 kick in 10 in the rally ended crouched, which never
# happens from the clean HOME stand the kick was trained on (exam: 0%) → it comes from the walker's handover stance.
#   - ball_lateral_speed (cost, AIM_LATERAL_WEIGHT): prices ball speed across the aimed direction.
#   - aim input: a per-episode aim angle ±AIM_RANGE_DEG (left +) rotates the kick direction every reward uses; the
#     actor sees it in head slot 2 (always 0 for kick-see → see kick_aim_obs for the scaling). Replaces the −7° hack
#     and lets a line-up stop at ~15° yaw error.
#   - placement fixed at kick-see's final ±2.5 cm forward / ±4 cm sideways (no restart of its schedule).
#   - walk_start: AIM_BANK_PROB of resets start from a recorded walker handover state (lineup_exam RECORD_HANDOVER:
#     arrival and after the 1 s settle, normal line-up at 1.5 and 3 cm and pass mode), not from HOME.
#   No crouch termination: upright already pays ~1% at the measured 28° crouch, and ending the episode there would
#   take away the chance to learn to straighten up.
AIM_RANGE_DEG = 15.0
AIM_GAIN = 0.2
AIM_LATERAL_WEIGHT = -8.0
AIM_BANK = "src/mjlab_microduck/tasks/data/kick_handover_states.pt"
AIM_BANK_PROB = 0.5


def make_microduck_ball_kick_aim_env_cfg(play: bool = False, walk_start: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_see_env_cfg(play=play)
    cfg.curriculum.pop("ball_placement", None)
    cfg.events["reset_ball"].params["noise_xy"] = SEE_NOISE_STAGES[-1][1]
    cfg.events["kick_aim"] = EventTermCfg(  # after reset_ball (sets the heading kick direction it rotates)
        func=microduck_mdp.kick_aim_reset, mode="reset", params={"aim_range_deg": AIM_RANGE_DEG},
    )
    for grp in ("actor", "critic"):  # the critic needs the aim too: it decides which ball direction pays
        cfg.observations[grp].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.kick_aim_obs, scale=SEE_OBS_SCALE, params={"aim_gain": AIM_GAIN},
        )
    cfg.rewards["ball_lateral_speed"] = RewardTermCfg(
        func=microduck_mdp.ball_lateral_speed, weight=AIM_LATERAL_WEIGHT, params={"asset_name": "ball"},
    )
    if walk_start:  # right after set_ground_state (keeps its yaw), before reset_ball (placed off the final pose)
        events = {}
        for k, v in cfg.events.items():
            events[k] = v
            if k == "set_ground_state":
                events["walk_start"] = EventTermCfg(
                    func=microduck_mdp.reset_robot_from_state_bank, mode="reset",
                    params={"bank_path": AIM_BANK, "prob": AIM_BANK_PROB},
                )
        assert "walk_start" in events
        cfg.events = events
    return cfg


# ── BallKickAimWalkStartDirGate: B's task with the miss priced by a Gaussian direction gate (card t_10eb33e0) ──
# Why (kick B@999 on the production model, kick-aim --walk, new bank): ball dir ≈ +2..5° + 0.7·aim → leftward offset,
# a rightward aim −15° lands at −9°, +4 cm & aim −15° misses by +18..22°. Diagnosis (notebook, 2026-12-10): the kick
# goes along the trunk at contact plus a foot-vs-trunk angle the policy sets from the aim; both A and B regress toward
# the "natural" left-of-centre right-foot kick because ball_lateral_speed prices every degree at a flat ~1.6% of the
# kick pay (a 10° miss keeps 83% of the reward), and the run was flat on it (plateau).
# ONE change: ball_lateral_speed removed, the kick pay itself gated by direction (ball_forward_velocity_aimed:
#   floor 0.3 + 0.7·exp(−(e/12°)²)) → 5° keeps 88%, 10° 61%, 15° 39%, ≥20° ~29% (never below a no-kick).
# Data swap (not a reward change): walker handover bank → the production-model recording from the adopted walker.
AIM_DIR_STD_DEG = 12.0
AIM_DIR_FLOOR = 0.3
AIM_BANK_NEWMODEL = "src/mjlab_microduck/tasks/data/kick_handover_states_avgvx_newmodel.pt"


def make_microduck_ball_kick_aim_dirgate_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_aim_env_cfg(play=play, walk_start=True)
    cfg.events["walk_start"].params["bank_path"] = AIM_BANK_NEWMODEL
    del cfg.rewards["ball_lateral_speed"]
    r = cfg.rewards["ball_forward_velocity"]
    r.func = microduck_mdp.ball_forward_velocity_aimed
    r.params = {**r.params, "dir_std_deg": AIM_DIR_STD_DEG, "floor": AIM_DIR_FLOOR}
    return cfg


# ── BallKickReach: kick the ball from where it is, toward an aim, at a commanded speed (card t_91337096) ────────
# Why (football game, notebook "Hierarchical team" + selector block): the scripted KICK needs a ~2 s line-up and a
# >= 4.5 s committed kick; from a random side the line-up takes 5-7 s; in the 3v3 game hier-kick is worth ~0 and the
# learned selector stops kicking (0.7% -> 0.2%). Kicks still score most goals without opponents (4.8 of 6.0).
# Measured kick-start distribution (scripts/football/game/record_kick_starts.py, hier-dribble vs scripted, 128 x 60 s,
# robots near the ball at the selector's 0.2 s decision points): ball x 0.04-0.26 m / y ±0.11 m (p5-p95) from the
# trunk root, ball speed median 0.10 m/s (p95 0.31), robot speed median 0.15 m/s, yaw rate ±1 rad/s; the hierarchical
# side is mid-DRIBBLE in 97% of them; the goal lies within ±30 deg of its heading in 56% (±15: 39%).
# Starts from kick-aim v2 (dirgate@299: aim gain ~0.95). Changes vs its task (BallKickAimWalkStartDirGate):
#   - reset (reset_kick_reach): 60% recorded game states (robot + ball as recorded, rolling balls included), 20% the
#     walker line-up bank (kick B's), 20% standing; non-game balls uniform in a reach box, half of them rolling up to
#     0.35 m/s in any direction. Box and aim range widen with REACH_STAGES from kick B's trained spot box / ±15 deg to
#     REACH_BOX / ±30 deg (reverse-curriculum: the frontier gets on-policy data; the game rows follow the box).
#   - ball estimate LIVE (offset from the kick spot + velocity, 1 cm / 0.02 m/s per-episode bias + per-step noise),
#     frozen at the touch; velocity + the target speed in the body slot (always 0 for kick B: scaled to ~±1 sd).
#   - kick pay only for KICK_WINDOW_S after the touch (latched by the ball's velocity jump): min(v_fwd / v*, 1) x the
#     dirgate direction gate; overshoot cost (v_fwd - v*) / v* in the same window. v* ~ U(VSTAR_RANGE) = the pass
#     input (game ball: travel ~ v^2 / 0.76 m, so 0.6 -> ~0.5 m, 1.0 -> ~1.3 m, 1.4 -> ~2.6 m). The window removes
#     the episode-long "keep the ball above the cap" incentive (kick B overshoots 1.0 by 35-50%), bounds the pay (no
#     jackpot) and ends the skill's business ~1 s after the touch: the option layer can hand back then. Time pressure
#     comes from the discount (gamma 0.99: a touch 0.5 s later is worth 0.78x); no explicit time cost (a per-step cost
#     would pay for falling = ending the episode).
#   - Everything else (stand rewards, support foot, regularizers, DR, pushes, 5 s episodes) unchanged.
REACH_GAME_BANK = "src/mjlab_microduck/tasks/data/kick_reach_game_starts_hierdribble.pt"
REACH_P_GAME, REACH_P_WALKER = 0.6, 0.2
REACH_BOX = (0.07, 0.28, -0.12, 0.12)          # ball centre from the trunk root, robot yaw frame (x lo, hi, y lo, hi)
REACH_AIM_DEG = (15.0, 30.0)                   # aim range at reach 0 / 1
REACH_ROLL_PROB, REACH_ROLL_MAX = 0.5, 0.35
REACH_STAGES = [(0, 0.25), (50, 0.5), (100, 0.75), (150, 1.0)]   # (iteration, reach)
VSTAR_RANGE = (0.6, 1.4)
KICK_WINDOW_S = 1.0
REACH_PAY_WEIGHT = 40.0        # x <= 1 for 50 steps: ~2000 per episode, ~dirgate's 12 x ~4.5 s of pay
REACH_OVERSHOOT_WEIGHT = -20.0


def make_microduck_ball_kick_reach_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_aim_dirgate_env_cfg(play=play)
    walker_bank = cfg.events["walk_start"].params["bank_path"]
    events = {}
    for k, v in cfg.events.items():
        if k in ("walk_start", "reset_ball", "kick_ball_estimate", "kick_aim"):
            continue
        events[k] = v
        if k == "set_ground_state":
            events["kick_reach"] = EventTermCfg(
                func=microduck_mdp.reset_kick_reach, mode="reset",
                params={"game_bank": REACH_GAME_BANK, "walker_bank": walker_bank, "p_game": REACH_P_GAME,
                        "p_walker": REACH_P_WALKER, "reach": 1.0 if play else REACH_STAGES[0][1],
                        "full_box": REACH_BOX, "aim_range_deg": REACH_AIM_DEG, "roll_prob": REACH_ROLL_PROB,
                        "roll_speed_max": REACH_ROLL_MAX, "vstar_range": VSTAR_RANGE},
            )
    assert "kick_reach" in events
    cfg.events = events
    for grp in ("actor", "critic"):
        cfg.observations[grp].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.kick_reach_ball_obs, scale=SEE_OBS_SCALE, params={"aim_gain": AIM_GAIN},
        )
        cfg.observations[grp].terms["body_command"] = ObservationTermCfg(func=microduck_mdp.kick_reach_cmd_obs)
    r = cfg.rewards
    del r["ball_forward_velocity"], r["ball_speed_overshoot"]
    r["kick_pay"] = RewardTermCfg(
        func=microduck_mdp.kick_reach_pay, weight=REACH_PAY_WEIGHT,
        params={"dir_std_deg": AIM_DIR_STD_DEG, "floor": AIM_DIR_FLOOR, "window_s": KICK_WINDOW_S},
    )
    r["kick_overshoot"] = RewardTermCfg(
        func=microduck_mdp.kick_reach_overshoot, weight=REACH_OVERSHOOT_WEIGHT, params={"window_s": KICK_WINDOW_S},
    )
    if not play:
        cfg.curriculum["reach"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={"event_name": "kick_reach",
                    "param_stages": [{"step": it * 24, "params": {"reach": s}} for it, s in REACH_STAGES]},
        )
    microduck_mdp.add_kick_launch_metrics(cfg)   # wandb skill metrics, read-only (rewards / obs unchanged)
    return cfg


# ── BallKickLaunch: BallKickReach with the kick scored at its LAUNCH (card t_cc54e853, Filip 15 Dec) ─────────────────
# Why (notebook "Forgiving kick" Result, reach@499): reach solved (game touch 94-98%) but the kick over-hits
# (v* 0.6 -> 1.16 m/s, slope ~0.4) and direction is the old sideways swing (~3.6 deg per cm of ball y, aim gain ~0.46,
# +9..+15 deg left on game starts). Two reward causes: (1) min(v / v*, 1) paid per step while the ball decelerates
# -> a kick AT v* falls below it within the window and pays less than an over-hit; under-speed cost 2x the overshoot;
# (2) the 0.3 gate floor pays 30% for any direction. Filip: "why pay only 1 s, what if slower is better?" -> score
# the launch itself (ball velocity 0.2 s after the touch): Laplace on |v_fwd - v*| (0.3 m/s) x gate (std 12, floor
# 0.1), paid from the launch to 1 s after the touch. Overshoot term removed (the score is symmetric). Reach curriculum
# held at its final stage (warm start from reach@499, trained there; Patch 5 would otherwise restart it at 0.25).
LAUNCH_PAY_WEIGHT = 50.0       # x <= 1 for 40 steps (0.2 -> 1.0 s after the touch): <= 2000, = reach's kick_pay mass
LAUNCH_DIR_FLOOR = 0.1
LAUNCH_SPEED_SCALE = 0.3


def make_microduck_ball_kick_launch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_reach_env_cfg(play=play)
    r = cfg.rewards
    del r["kick_pay"], r["kick_overshoot"]
    r["kick_launch"] = RewardTermCfg(
        func=microduck_mdp.kick_launch_pay, weight=LAUNCH_PAY_WEIGHT,
        params={"dir_std_deg": AIM_DIR_STD_DEG, "floor": LAUNCH_DIR_FLOOR, "speed_scale": LAUNCH_SPEED_SCALE,
                "window_s": KICK_WINDOW_S},
    )
    cfg.curriculum.pop("reach", None)
    cfg.events["kick_reach"].params["reach"] = 1.0
    return cfg


# ── BallKickLaunchDirLaplace: the launch pay with a Laplace direction term (Filip 15 Dec, go) ──────────────────────
# Why (notebook "Kick launch reward" Result, launch@200): speed control works (launch slope 0.74) but direction did not
# move (game within 10 deg 34-39%, side rows +35/-15, aim +-25 half realised): the Gaussian 12-deg gate has slope
# 0.016/deg at 20 deg, 0.0007 at 30, 0.0001 at 35 -> errors past ~25 deg all pay the floor. exp(-|e| / 20 deg) keeps a
# slope everywhere (0.026/deg at 20, 0.0078 at 35 with the 0.9 factor). ONE change: the direction shape (floor 0.1, speed
# Laplace, weight, window unchanged). Note at e = 0..10 deg the Laplace is lower than the Gaussian (0.61 vs 0.55 at 10)
# -> a slightly smaller pay mass for kicks that are already good; accepted (relative advantage is what PPO sees).
LAUNCH_DIR_LAPLACE_DEG = 20.0


def make_microduck_ball_kick_launch_dir_laplace_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_launch_env_cfg(play=play)
    cfg.rewards["kick_launch"].params = {**cfg.rewards["kick_launch"].params, "dir_std_deg": LAUNCH_DIR_LAPLACE_DEG,
                                         "dir_shape": "laplace"}
    return cfg


# ── BallKickReposition: a kick that may step / turn before it kicks (card t_d6fe4a7c, Filip 16 Dec) ─────────────────
# Why (notebook "Kick direction: Laplace" Result): across 3 reward shapes the reach/launch kicks strike within ~0.2 s and
# the launch direction stays a FIXED function of where the ball is (~3.7 deg per cm of ball y, aim gain ~0.45, +offset):
# the robot never repositions. Aiming a side ball needs a step or a turn first = a new behaviour, which a warm start from
# the reflex does not find while (1) the reflex is nearly as good as the target on most draws (aim +-30 uniform, the
# reflex already lands within ~15-20 deg) and (2) the discount makes 0.7 s of repositioning cost 30% of the pay.
# Changes vs BallKickLaunchDirLaplace (warm start: launch@200 of BallKickLaunch, the speed-input candidate):
#   - aim relative to the reflex: aim = clip(natural(ball y) + U(+-offset), +-AIM_MAX) (kick_natural_dir = launch@200's
#     fitted aim-0 direction), offset curriculum 20 -> 45 deg, so the reflex becomes unprofitable step by step
#     (a 40-deg offset leaves the reflex ~22 deg off -> Laplace pays 0.40 vs 1.0).
#   - time: the PPO discount is undone up to REPO_FREE_S (a kick at 1.0 s worth as much as at 0.2 s), replaced by a mild
#     exp(-t / 5 s) (18% per second), and no pay for a touch after REPO_DEADLINE_S. The critic sees the episode time
#     (body slot 3, critic only; the actor's obs are unchanged).
#   - the kick latch needs the ball at >= REPO_KICK_MIN_SPEED after the strike: a dribble nudge while stepping up to
#     the ball no longer counts as THE kick (game nudges leave it at ~0.1-0.3 m/s; launch@200's kicks >= 0.77).
#   - wider side balls for the non-game starts (box y +-0.12 -> +-0.16 m); game starts as recorded.
# Unchanged: the launch score itself (Laplace 20 deg direction x speed Laplace 0.3, floor 0.1, weight 50, window 1 s
# after the touch: bounded, latched, a product so a fast wrong kick pays little), stand/support/regularizer terms, DR.
REPO_AIM_OFFSET_STAGES = [(0, 20.0), (100, 30.0), (200, 40.0), (300, 45.0)]   # (iteration, max |aim - natural| deg)
REPO_NATURAL_DIR = (3.0, 350.0, 40.0)        # deg, deg per m of ball y from the spot, clip deg (kick_natural_dir)
REPO_AIM_MAX_DEG = 60.0
REPO_KICK_MIN_SPEED = 0.45                   # m/s after the strike
REPO_FREE_S, REPO_TAU_S, REPO_DEADLINE_S = 1.0, 5.0, 2.0
REPO_BOX = (0.07, 0.28, -0.16, 0.16)
REPO_CRITIC_TIME_SCALE = 0.005               # 2 s -> 0.01 = ~1 sd of the empty slot's divisor
REPO_GAMMA = 0.99                            # = the runner's PPO gamma (test-locked): the discount being undone


def make_microduck_ball_kick_reposition_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_launch_dir_laplace_env_cfg(play=play)
    kp = cfg.events["kick_reach"].params
    kp.update(kick_min_speed=REPO_KICK_MIN_SPEED, natural_dir=REPO_NATURAL_DIR, aim_max_deg=REPO_AIM_MAX_DEG,
              full_box=REPO_BOX,
              aim_offset_deg=REPO_AIM_OFFSET_STAGES[-1][1] if play else REPO_AIM_OFFSET_STAGES[0][1])
    r = cfg.rewards["kick_launch"]
    r.params = {**r.params, "free_s": REPO_FREE_S, "comp_gamma": REPO_GAMMA, "tau_s": REPO_TAU_S,
                "deadline_s": REPO_DEADLINE_S}
    for grp in ("actor", "critic"):
        hc = cfg.observations[grp].terms["head_command"]
        hc.params = {**(hc.params or {}), "live_aim": True}
    cfg.observations["critic"].terms["body_command"] = ObservationTermCfg(
        func=microduck_mdp.kick_reach_cmd_obs, params={"time_scale": REPO_CRITIC_TIME_SCALE})
    if not play:
        cfg.curriculum["aim_offset"] = CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={"event_name": "kick_reach", "param_stages": [
                {"step": it * 24, "params": {"aim_offset_deg": o}} for it, o in REPO_AIM_OFFSET_STAGES]},
        )
    microduck_mdp.add_kick_launch_metrics(cfg, buckets=True)   # + within10 per aim-offset bucket
    return cfg


# ── RL runner config ──────────────────────────────────────────────────────────

def _ball_kick_rl_cfg(kick_foot: str) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,  # normalizer MUST be baked into ONNX by export.py
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=PpoWithSymmetryCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
        ),
        wandb_project="mjlab_microduck",
        experiment_name=f"ball_kick_{kick_foot}",
        run_name=f"ball_kick_{kick_foot}",
        save_interval=250,
        num_steps_per_env=24,
        max_iterations=10_000,
    )


MicroduckBallKickRlCfg = _ball_kick_rl_cfg(KICK_FOOT)
MicroduckBallKickLeftRlCfg = _ball_kick_rl_cfg("left")


MicroduckBallKickSeeRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_see_right", run_name="ball_kick_see_right", max_iterations=1000,
)


MicroduckBallKickAimRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_aim", run_name="ball_kick_aim", max_iterations=1000,
)
MicroduckBallKickAimWalkStartRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_aim_walkstart", run_name="ball_kick_aim_walkstart",
    max_iterations=1000,
)
MicroduckBallKickAimWalkStartDirGateRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_aim_walkstart_dirgate", run_name="ball_kick_aim_walkstart_dirgate",
    max_iterations=300, save_interval=50,
)
MicroduckBallKickReachRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_reach", run_name="ball_kick_reach",
    max_iterations=500, save_interval=50,
)
MicroduckBallKickLaunchRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_launch", run_name="ball_kick_launch",
    max_iterations=300, save_interval=50,
)
MicroduckBallKickLaunchDirLaplaceRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_launch_dirlaplace", run_name="ball_kick_launch_dirlaplace",
    max_iterations=300, save_interval=50,
)
MicroduckBallKickRepositionRlCfg = dataclasses.replace(
    MicroduckBallKickRlCfg, experiment_name="ball_kick_reposition", run_name="ball_kick_reposition",
    max_iterations=600, save_interval=50,
)
