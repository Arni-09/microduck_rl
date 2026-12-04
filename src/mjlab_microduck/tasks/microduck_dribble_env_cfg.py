"""Microduck Dribble task — walk as commanded while keeping a ball in front.

The twist command means the same as in the walk ("go this way at this
speed"); the ball has to come along. Rewards = the velocity recipe verbatim +
a ball-keeping layer (ball just ahead of the feet, ball moving at the commanded
velocity, ball inside the camera view). Losing the ball (> 0.5 m) ends the
episode.

Perception (the reason this differs from BallKick, which is ball-blind):
  - The real head camera is an IMX219, 62° across the sensor's long axis,
    mounted a quarter turn off → 62° VERTICAL × ~37° horizontal (runtime repo
    mediad/src/camera.rs, validated on hardware 2026-09-08). Beta boards carry
    a GC2093 whose FOV is unmeasured — re-check FOV_* once it is.
  - Measured in sim at STAND: with the head at HOME the floor is only visible
    beyond ~48 cm, i.e. the robot cannot see a ball at its feet. Neck -0.3 /
    head +0.6 (52° down) sees ~12–60 cm → HEAD_LOOK_DOWN is the head target.
  - Actor obs: [x, y, visible, 0] of the ball in the robot's yaw frame,
    noisy, with dropout and 40–100 ms latency; out of view → last-seen value
    with visible=0 (mdp.dribble_ball_obs). The critic gets the true state.

Obs slots (61D layout kept, so it hot-swaps with the walk):
  - The ball obs lives in the HEAD-COMMAND slot (4D). Not the body slot: this
    task warm-starts from a walk whose normalizer is frozen (count ~4e9) with
    body-slot std 0.003 — a 0.13 m ball offset there would be a ~10σ input.
    Head-slot std is ~0.6–0.8, so ball values land in-distribution.
    RUNTIME CONTRACT: feed [ball_x, ball_y, visible, 0] in head_pose slots.
  - Body slot (6D) is zero-padded in the actor (zeros are in-distribution).
  - The head is driven by the policy towards HEAD_LOOK_DOWN through the
    inherited head_pose_tracking reward (the command is fixed, not observed).

Physics: ball.xml's rolling friction is inert (default condim=3 → the sim
ball rolls forever). Here the ball gets condim=6 (dribble only; ball.xml is
untouched, BallKick is tuned on it) and its rolling-friction coefficient is
randomized — Coulomb rolling resistance. MEASURED in this env (ball rolled
away at 0.5 m/s): μ_roll 0.001 → 0.08 m/s² (hard floor, ~6 s to stop),
0.003 → 0.44, 0.006 → 0.73 m/s² (carpet, ~0.7 s). Re-measure on the real
floor (roll the ball, time it) and move the range if it is outside this.
NOT dof_damping on the ball's free joint: per-env damping there made the warp
solver blow the ball up to >1e9 m/s in 100% of envs (scripted stress test).

WARM START from your walk checkpoint (same 61D obs / 76D critic / 512-256-128):
    MICRODUCK_WARM_START=1 uv run train Mjlab-Dribble-Flat-MicroDuck \
        --env.scene.num-envs 4096 --agent.resume True \
        --agent.load-run <run_dir> --agent.load-checkpoint model_N.pt
The inherited velocity curricula are collapsed to their final stage (the walk
already exists); the critic's ball-velocity block is scaled (CRITIC_BALL_SCALE)
for the same frozen-normalizer reason.
"""

import dataclasses
import math
import os

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_BALL_CFG,
    MICRODUCK_STANDUP_ROBOT_CFG,
    get_ball_spec,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final
from mjlab_microduck.tasks.symmetry import DRIBBLE_SYMMETRY_CFG, PpoWithSymmetryCfg

# Warm start from a trained walk (see docstring) — keyed off the SAME env var
# as mdp.py Patch 5 (forwarded into HF Jobs), so "curricula collapsed" and
# "counters restarted on load" can never disagree. Unset = from scratch: the
# inherited velocity curricula run from stage 0.
WARM_START = os.environ.get(microduck_mdp.WARM_START_ENV, "") not in ("", "0")

# ── Ball ──────────────────────────────────────────────────────────────────────
BALL_RADIUS = 0.035
BALL_SPAWN = (0.14, 0.0)          # yaw frame, m (toes at ~+0.034)
BALL_SPAWN_NOISE = 0.03           # ± per axis
BALL_TARGET = (0.13, 0.0)         # where the ball should stay, yaw frame
BALL_TARGET_STD = 0.08
BALL_VEL_STD = 0.15               # m/s
BALL_LOST_DIST = 0.5
BALL_FRICTION_RANGE = (0.3, 0.8)
BALL_ROLLING_FRICTION_RANGE = (0.001, 0.006)  # see docstring

# ── Perception ────────────────────────────────────────────────────────────────
FOV_V_DEG = (58.0, 66.0)          # nominal 62 (IMX219)
FOV_H_DEG = (34.0, 40.0)          # nominal ~37 (16:9 crop of the 62°)
BALL_OBS_NOISE_ABS = 0.01         # m
BALL_OBS_NOISE_REL = 0.05         # × distance
BALL_OBS_DROPOUT = 0.1
BALL_OBS_LAG = (2, 5)             # steps @ 50 Hz = 40–100 ms
CRITIC_BALL_SCALE = 0.02          # see docstring (frozen critic normalizer)

# Head target: delta from HOME [neck_pitch, head_pitch, head_yaw, head_roll].
HEAD_LOOK_DOWN = (-0.3, 0.6, 0.0, 0.0)

# ── Commands (yaw frame) ──────────────────────────────────────────────────────
CMD_LIN_X = (0.0, 0.3)            # no backward dribbling
CMD_LIN_Y = (-0.1, 0.1)
CMD_ANG_Z = (-0.6, 0.6)
TURN_IN_PLACE_FRACTION = 0.05     # orbiting a ball in place is hard; keep it rare

# ── Rewards ───────────────────────────────────────────────────────────────────
W_BALL_PROXIMITY = 2.0
W_BALL_VELOCITY = 2.0
W_BALL_VISIBLE = 0.5


def _rolling_ball_spec() -> mujoco.MjSpec:
    """ball.xml with condim=6, so its rolling friction actually acts."""
    spec = get_ball_spec()
    spec.geom("ball_geom").condim = 6
    return spec


def make_microduck_dribble_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    # Walk layer: the velocity recipe, verbatim (DR, obs noise, delays, NaN guard).
    cfg = make_microduck_velocity_env_cfg(play=play, rough=False)
    if WARM_START and not play:
        _collapse_curricula_to_final(cfg)

    # Ground-contact model: the ball must be able to hit shins, not only the
    # walk model's foot pads. Robot MUST stay the first entity.
    cfg.scene.entities = {
        "robot": MICRODUCK_STANDUP_ROBOT_CFG,
        "ball": dataclasses.replace(MICRODUCK_BALL_CFG, spec_fn=_rolling_ball_spec),
    }
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 50)

    # ── Commands ──────────────────────────────────────────────────────────────
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = CMD_LIN_X
    twist.ranges.lin_vel_y = CMD_LIN_Y
    twist.ranges.ang_vel_z = CMD_ANG_Z
    twist.rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION

    # Fixed look-down head target (not observed: the head slot carries the ball).
    cfg.commands["head_pose"].ranges = tuple((v, v) for v in HEAD_LOOK_DOWN)
    del cfg.curriculum["head_pose_range"]
    del cfg.commands["body_pose"]
    del cfg.rewards["body_pose_tracking"]
    del cfg.curriculum["body_pose_range"]

    # ── Observations: same 61D actor / 76D critic shapes as the walk ──────────
    cfg.observations["actor"].terms["head_command"] = ObservationTermCfg(
        func=microduck_mdp.dribble_ball_obs,
        params={
            "noise_abs": BALL_OBS_NOISE_ABS,
            "noise_rel": BALL_OBS_NOISE_REL,
            "dropout_prob": BALL_OBS_DROPOUT,
        },
        delay_min_lag=BALL_OBS_LAG[0],
        delay_max_lag=BALL_OBS_LAG[1],
    )
    cfg.observations["actor"].terms["body_command"] = ObservationTermCfg(
        func=microduck_mdp.zero_command_padding, params={"dim": 6},
    )
    # Critic: true ball position + in-view (head slot, unscaled — its normalizer
    # is wide) and true ball velocity (body slot, scaled — narrow normalizer).
    cfg.observations["critic"].terms["head_command"] = ObservationTermCfg(
        func=microduck_mdp.dribble_ball_obs_privileged_pos,
    )
    cfg.observations["critic"].terms["body_command"] = ObservationTermCfg(
        func=microduck_mdp.dribble_ball_obs_privileged, scale=CRITIC_BALL_SCALE,
    )

    # ── Rewards: ball-keeping layer on top of the walk ────────────────────────
    cfg.rewards["ball_proximity"] = RewardTermCfg(
        func=microduck_mdp.dribble_ball_proximity,
        weight=W_BALL_PROXIMITY,
        params={"target": BALL_TARGET, "std": BALL_TARGET_STD},
    )
    cfg.rewards["ball_velocity"] = RewardTermCfg(
        func=microduck_mdp.dribble_ball_velocity_tracking,
        weight=W_BALL_VELOCITY,
        params={"command_name": "twist", "std": BALL_VEL_STD},
    )
    cfg.rewards["ball_visible"] = RewardTermCfg(
        func=microduck_mdp.dribble_ball_visible, weight=W_BALL_VISIBLE,
    )

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["ball_lost"] = TerminationTermCfg(
        func=microduck_mdp.dribble_ball_lost,
        params={"max_dist": BALL_LOST_DIST},
        time_out=False,
    )

    # ── Events (order matters: ball after the robot reset, perception after ball)
    cfg.events["reset_ball"] = EventTermCfg(
        func=microduck_mdp.reset_ball_in_front_of_foot,
        mode="reset",
        params={"offset": BALL_SPAWN, "noise_xy": BALL_SPAWN_NOISE, "ball_radius": BALL_RADIUS},
    )
    cfg.events["reset_dribble_perception"] = EventTermCfg(
        func=microduck_mdp.reset_dribble_perception,
        mode="reset",
        params={"vfov_deg": FOV_V_DEG, "hfov_deg": FOV_H_DEG},
    )
    cfg.events["ball_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("ball", geom_names=("ball_geom",)),
            "operation": "abs",
            "axes": [0, 2],  # sliding, rolling
            "ranges": {0: BALL_FRICTION_RANGE, 2: BALL_ROLLING_FRICTION_RANGE},
        },
    )

    return cfg


MicroduckDribbleRlCfg = RslRlOnPolicyRunnerCfg(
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
        symmetry_cfg=None,  # ball obs is not in the mirror table
    ),
    wandb_project="mjlab_microduck",
    experiment_name="dribble",
    run_name="dribble",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=3000,
)


# ── Dribble v2: follow the command, not just keep the ball ───────────────────
# Skill exam of dribble-legs-seed1@9999 (scripts/skill_exam.py, 2026-11-22): ball kept 100%, but
# asked 0.1 m/s → stands still, asked turn ±0.4 → +0.09 / -0.05 rad/s. The walk's tracking stds
# forgive that: ignoring a 0.4 rad/s turn still pays exp(-0.16/0.5)=73% (std 0.707), standing at
# 0.1 m/s pays 90% (std 0.316) — while turning risks losing the ball (episode ends).
# Fix: strict Gaussian (the error we care about) + the old loose one (keeps a gradient far away),
# same total weight per term so the reward mass and the regularizers' relative strength stay.
LIN_FINE_W, LIN_FINE_STD = 1.5, 0.1
ANG_FINE_W, ANG_FINE_STD = 1.5, 0.25
COARSE_W = 0.5  # old std kept, weight 2.0 -> 0.5


def make_microduck_dribble2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _strict_tracking(make_microduck_dribble_env_cfg(play=play))


def _strict_tracking(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    for name, w, std in (("track_linear_velocity", LIN_FINE_W, LIN_FINE_STD),
                         ("track_angular_velocity", ANG_FINE_W, ANG_FINE_STD)):
        old = cfg.rewards[name]
        cfg.rewards[name + "_coarse"] = dataclasses.replace(old, weight=COARSE_W, params=dict(old.params))
        old.weight, old.params = w, {**old.params, "std": std}
    return cfg


MicroduckDribble2RlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble2", run_name="dribble2",
)


# ── Dribble v3: turn with the ball, starting from the walker ──────────────────
# dribble2-seed1@2999 exam (2026-11-23): straight 0.1/0.2/0.3 all pass, turns ±0.4/±0.6 → ~0.
# Its turn reward sat flat from it 300 on. v1 (warm start from walk 38250, which turns ±0.75)
# had frozen by it 250 — ball kept by standing still — and only relearned forward walking.
# Cause: a turn lets the ball drift sideways, and ball_proximity's 8 cm std made that cost
# more than tracking the turn paid. Fix: v2 tracking + sideways ball std widened with the
# commanded turn + turn range grown from ±0.15 (slow drift, small foot corrections are
# learnable) to ±0.6. Warm start from the walker so its turning gait is the starting point.
TURN_STAGES = [  # iteration × 24 = env steps; forward range stays 0.3 (CMD_LIN_X)
    {"step": 0,         "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.15},
    {"step": 500 * 24,  "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.3},
    {"step": 1000 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.45},
    {"step": 1500 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": CMD_ANG_Z[1]},
]
BALL_LAT_STD_PER_TURN = 0.2  # m per rad/s: lateral std 0.08 → 0.11 at 0.15, 0.20 at 0.6


def _add_turning(cfg, play: bool, stages: list[dict], prox_func=None) -> ManagerBasedRlEnvCfg:
    prox = cfg.rewards["ball_proximity"]
    prox.func = prox_func or microduck_mdp.dribble_ball_proximity_turning
    prox.params = {**prox.params, "lat_std_per_turn": BALL_LAT_STD_PER_TURN, "command_name": "twist"}
    if not play:
        cfg.curriculum["turn_range"] = CurriculumTermCfg(
            func=microduck_mdp.velocity_command_ranges_curriculum,
            params={"command_name": "twist", "velocity_stages": stages,
                    "forward_only": True, "update_lin_vel_y": False},
        )
    return cfg


def make_microduck_dribble3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _add_turning(make_microduck_dribble2_env_cfg(play=play), play, TURN_STAGES)


MicroduckDribble3RlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble3", run_name="dribble3",
)


# ── Dribble v4 / v5: two 500-iteration probes (2026-11-24) ────────────────────
# dribble3-seed1 (walker start + v2 strict tracking) froze for all 3000 it: every exam row 0 m/s.
# v1 escaped the same freeze by ~it 1000 under the loose tracking; strict std 0.1 pays 2% for
# standing when 0.2 is asked → no gradient out. Runs are now 500 it first, then continued.
# Turn stages compressed so a 500-it check already sees ±0.3 (continuation resumes them).
TURN_STAGES_FAST = [
    {"step": 0,        "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.15},
    {"step": 250 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.3},
    {"step": 500 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.45},
    {"step": 750 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": CMD_ANG_Z[1]},
]


def _probe(cfg, play: bool, prox_func=None) -> ManagerBasedRlEnvCfg:
    # Always warm-started, then continued in 500-it chunks WITHOUT MICRODUCK_WARM_START (resume):
    # pin the inherited walk curricula to final here too, or a continuation would re-run them
    # from their early stages at the restored step counter. Idempotent with the warm-start pin.
    if not play:
        _collapse_curricula_to_final(cfg)
    return _add_turning(cfg, play, TURN_STAGES_FAST, prox_func)


def make_microduck_dribble4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """From the walker: v1's loose tracking (gradient while frozen) + turning changes +
    ball proximity that pays only while the body follows the command (anti-freeze)."""
    return _probe(make_microduck_dribble_env_cfg(play=play), play, microduck_mdp.dribble_ball_proximity_following)


def make_microduck_dribble5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """From dribble2-seed1@2999 (already dribbles straight at 0.1-0.3): v2 + turning changes."""
    return _probe(make_microduck_dribble2_env_cfg(play=play), play)


def make_microduck_dribble6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """v5 + v4's following gate: from dribble2@2999, ignoring a turn now costs ball reward."""
    return _probe(make_microduck_dribble2_env_cfg(play=play), play, microduck_mdp.dribble_ball_proximity_following)


MicroduckDribble4RlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble4", run_name="dribble4", max_iterations=500,
)
MicroduckDribble5RlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble5", run_name="dribble5", max_iterations=500,
)
def make_microduck_dribble7_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """v4 + v2's strict tracking, turn range at full ±0.6 from step 0. Warm start from
    dribble4-walk-seed1-c2@998, which already moves and turns ~1/3 of asked under v1's loose
    tracking (ignoring a 0.4 rad/s turn still pays 73% there). Strict froze v3 only because
    that start was frozen; v2 showed it sharpens a dribbler that already moves."""
    cfg = _strict_tracking(make_microduck_dribble4_env_cfg(play=play))
    if not play:
        cfg.curriculum["turn_range"].params["velocity_stages"] = [{**TURN_STAGES_FAST[-1], "step": 0}]
    return cfg


MicroduckDribble7RlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble7", run_name="dribble7", max_iterations=500,
)


# Tight following gate (was "v8"): dribble4's recipe, but ball_proximity pays almost nothing unless the body follows
# the command. With dribble4's gate (lin_std 0.2, ang_std 0.5) ignoring a 0.4 rad/s turn still pays 53% and standing
# at 0.1 m/s 78%; dribble4 plateaued at ~1/3 of asked turns and stands at 0.1. Here: ignore 0.4 turn → 2%, stand at
# 0.1 → 37%. Separate strict tracking terms (dribble7) didn't help: they are small next to the ball rewards.
TIGHT_GATE = {"lin_std": 0.1, "ang_std": 0.2}


def make_microduck_dribble_turn_tightgate_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble4_env_cfg(play=play)
    prox = cfg.rewards["ball_proximity"]
    prox.params = {**prox.params, **TIGHT_GATE}
    if not play:
        cfg.curriculum["turn_range"].params["velocity_stages"] = [{**TURN_STAGES_FAST[-1], "step": 0}]
    return cfg


MicroduckDribbleTurnTightGateRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_turn_tightgate", run_name="dribble_turn_tightgate", max_iterations=500,
)
MicroduckDribble6RlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble6", run_name="dribble6", max_iterations=500,
)


# Turn-gate + mirror symmetry. Every dribbler since dribble4 turns right more than left (turn-gate@1497 at ±0.4:
# +0.13 / -0.18; dribble7 lost left turns almost completely) and symmetry was off ("ball obs not in the mirror table").
# ONE change vs continuing turn-gate: the mirror loss (walk's coefficient) with the ball's y negated. Turn range at its
# final ±0.6 from step 0 = where turn-gate-c3 already was (warm start would otherwise restart it at ±0.15).
def make_microduck_dribble_turngate_sym_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble4_env_cfg(play=play)
    if not play:
        cfg.curriculum["turn_range"].params["velocity_stages"] = [{**TURN_STAGES_FAST[-1], "step": 0}]
    return cfg


MicroduckDribbleTurnGateSymRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_turngate_sym", run_name="dribble_turngate_sym",
    max_iterations=500,
    algorithm=dataclasses.replace(MicroduckDribbleRlCfg.algorithm, symmetry_cfg=DRIBBLE_SYMMETRY_CFG),
)


# ── Dribble with a free head on the GC2093 (2026-11-26) ──────────────────────
# The camera the robots ship with is the GC2093 (beta/face board V1.0): upright, fx 695.6 px @1280×720
# (Pollen, provisional) → 85.2° × 54.7°. scripts/camera_view.py: no fixed head pose keeps a ball in view
# from 8 cm to 1 m, so the head target is dropped entirely: the policy aims the head itself.
#   - head_pose_tracking / head_pose_bias removed (the head is 280 g, ~38% of the robot: freeing it also
#     changes balance — watch the walk/turn rows).
#   - ball_centered: in view × exp(-r²/0.6²), r = offset from the image centre in half-FOV units.
#   - head joint velocity penalty: fast head moves blur the real image and shake the ball estimate.
#   - Memory obs: last-seen ball held in the world frame (moves with the robot) + age since seen in the
#     4th head slot (was always 0). Same 61D shape → warm start from turn-gate (dribble4) @1497 works.
#   - FOV ±10% around the GC2093 nominal, camera mount pitch error ±3°.
# Base: dribble4 (loose tracking + follow gate), turn range at its final ±0.6 from step 0.
GC2093_FOV_V_DEG = (49.0, 60.0)   # nominal 54.7
GC2093_FOV_H_DEG = (77.0, 94.0)   # nominal 85.2
CAM_PITCH_ERR_DEG = 3.0
BALL_AGE_MAX_S = 2.0
W_BALL_CENTERED = 1.0
BALL_CENTERED_STD = 0.6
W_HEAD_VEL = -0.02                # per (rad/s)²: 0.5 rad/s tracking ≈ -0.005, 3 rad/s flick ≈ -0.18


def make_microduck_dribble_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble4_env_cfg(play=play)
    if not play:
        cfg.curriculum["turn_range"].params["velocity_stages"] = [{**TURN_STAGES_FAST[-1], "step": 0}]

    # Free head: no pose objective at all.
    for name in ("head_pose_tracking", "head_pose_bias"):
        cfg.rewards.pop(name, None)
    cfg.curriculum.pop("head_pose_bias_weight", None)

    cfg.observations["actor"].terms["head_command"].func = microduck_mdp.dribble_ball_obs_memory
    cfg.observations["actor"].terms["head_command"].params["max_age_s"] = BALL_AGE_MAX_S
    cfg.events["reset_dribble_perception"].params = {
        "vfov_deg": GC2093_FOV_V_DEG, "hfov_deg": GC2093_FOV_H_DEG, "cam_pitch_deg": CAM_PITCH_ERR_DEG,
    }

    cfg.rewards["ball_centered"] = RewardTermCfg(
        func=microduck_mdp.dribble_ball_centered, weight=W_BALL_CENTERED, params={"std": BALL_CENTERED_STD},
    )
    cfg.rewards["head_joint_vel"] = RewardTermCfg(func=microduck_mdp.neck_joint_vel_l2, weight=W_HEAD_VEL)
    return cfg


MicroduckDribbleHeadRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_head", run_name="dribble_head", max_iterations=500,
)


# ── Dribble with ground-truth ball (2026-11-27): is turning limited by perception or by control? ─────
# Six dribble setups plateau at ~0.15 rad/s turning, all seeing the ball through a camera model (noise,
# dropout, 40–100 ms lag, stale when out of view). A/B against dribble4's own run (walk 38250 → turn-gate):
# same start, rewards, gate, head target and turn schedule; ONE change: the actor gets the true ball position
# every step, and the camera-only ball_visible reward goes. Not a warm start from turn-gate: free head showed
# a dribbler's turning habit survives a changed setup. Compare at the same iteration (dribble4 @998 / @1497).
# Turns better → perception was the limit; same ~0.15 → the limit is control/reward, not seeing.
def make_microduck_dribble_truth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble4_env_cfg(play=play)
    cfg.observations["actor"].terms["head_command"] = ObservationTermCfg(func=microduck_mdp.dribble_ball_obs_truth)
    cfg.rewards.pop("ball_visible")
    return cfg


MicroduckDribbleTruthRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_truth", run_name="dribble_truth", max_iterations=500,
)


# ── Dribble toward a world direction (DribbleBot-style), 2026-12-03 ──────────
# Six reward setups and a true-ball diagnostic (dribble-truth, 3 Dec) all end at ~0.1–0.15 rad/s turning with the
# ball: a turn-RATE command never ends, and the ball reward is earned along the robot's own heading, so turning is
# pure risk. Here the command is the world direction and speed the BALL should move (BallDirectionCommand): the goal
# stays put while the robot turns, cmd slot 2 carries the heading error (a turn hint the walker already reads), and
# every reward that reads the command (ball_velocity, speed/turn tracking, the follow gate) now refers to that goal,
# so turning is how the reward is earned. Losing the ball ends the episode only at 1.0 m (was 0.5) so a turn that
# lets the ball roll off can still be recovered.
# Base: the free-head GC2093 dribbler (camera, ball memory, rewards unchanged); its turn-rate curriculum is replaced
# by a direction curriculum: target within ±45° → ±90° (it 150) → ±180° (it 300).
#
# v2 (same day, before any run): three changes after the first draft —
#   - ball_velocity reads the FULL world goal (mdp.dribble_ball_direction_velocity), not the twist slot. The slot is
#     scaled to 0 while facing away (needed: the walker reads it as "walk this way", a goal behind would read "walk
#     backwards, away from the ball"), but a reward on it paid 2.0 for parking the ball during a turn and forbade
#     arcing round with it. Now a parked ball pays 17% while facing away; the policy picks how to turn.
#   - target held 8–12 s (was the walk's 3–8 s): a 180° turn with the ball takes the start policy ~8 s, so most
#     goals were replaced before the robot ever faced them and earned the push.
#   - speed 0.1–0.3 m/s (was 0–0.3): below 0.1 a still ball already pays ~90% of the ball reward, so the direction
#     carries no signal; previous dribblers also just stood at 0.1. Standing envs still teach "hold the ball".
BALL_DIR_LOST_DIST = 1.0
BALL_DIR_HEADING_CLIP = 1.0
BALL_DIR_RESAMPLE_S = (8.0, 12.0)
BALL_DIR_SPEED = (0.1, CMD_LIN_X[1])
BALL_DIR_OFFSET_STAGES = [
    {"step": 0,        "max_offset": math.pi / 4},
    {"step": 150 * 24, "max_offset": math.pi / 2},
    {"step": 300 * 24, "max_offset": math.pi},
]


def make_microduck_dribble_dir_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble_head_env_cfg(play=play)
    old = cfg.commands["twist"]
    fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    fields.update(rel_turn_in_place_envs=0.0, heading_clip=BALL_DIR_HEADING_CLIP,
                  resampling_time_range=BALL_DIR_RESAMPLE_S,
                  ranges=dataclasses.replace(old.ranges, lin_vel_x=BALL_DIR_SPEED),
                  max_offset=math.pi if play else BALL_DIR_OFFSET_STAGES[0]["max_offset"])
    cfg.commands["twist"] = microduck_mdp.BallDirectionCommandCfg(**fields)
    cfg.rewards["ball_velocity"].func = microduck_mdp.dribble_ball_direction_velocity
    cfg.curriculum.pop("turn_range", None)
    if not play:
        cfg.curriculum["direction_range"] = CurriculumTermCfg(
            func=microduck_mdp.ball_direction_offset_curriculum,
            params={"command_name": "twist", "stages": BALL_DIR_OFFSET_STAGES},
        )
    cfg.terminations["ball_lost"].params["max_dist"] = BALL_DIR_LOST_DIST
    return cfg


MicroduckDribbleDirRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_dir", run_name="dribble_dir", max_iterations=500,
)


# ── Ablation: turn-RATE command with everything else as DribbleDir v2 (2026-12-04) ─────────────
# DribbleDir turns 180° with the ball in ~4 s; every turn-rate dribbler stayed at ~0.1–0.15 rad/s. Which part did
# it? This arm keeps the relative (turn-rate) command of dribble-head and copies every other DribbleDir v2 setting:
# same start (dribble-head c2@750), seed, 500 it, rewards (functions and weights), targets held 8–12 s, speed
# 0.1–0.3, ball lost at 1.0 m, turn-in-place share 5% (≈ DribbleDir's share of time spent facing >90° away).
# Turn range ±0.6 → ±0.8 (it 150) → ±1.0 (it 300), paced like DribbleDir's ±45° → ±90° → ±180° and topping out
# at its heading clip (1.0 rad/s). The ball reward is the usual yaw-frame one: under a rate command the commanded
# ball direction IS the robot's own heading, so it already pays the full goal (there is no world goal to point at).
# Same exam as DribbleDir (dribble_dir_exam: its heading-error encoding works as an outer P-controller for any
# twist policy, like the baseline) + skill_exam dribble_head (constant turn-rate rows).
DRIBBLE_RATE_STAGES = [
    {"step": 0,        "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.6},
    {"step": 150 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": 0.8},
    {"step": 300 * 24, "lin_vel_range": CMD_LIN_X[1], "ang_vel_range": BALL_DIR_HEADING_CLIP},
]


def make_microduck_dribble_rate_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble_head_env_cfg(play=play)
    tw = cfg.commands["twist"]
    tw.resampling_time_range = BALL_DIR_RESAMPLE_S
    tw.ranges.lin_vel_x = BALL_DIR_SPEED
    tw.ranges.ang_vel_z = (-BALL_DIR_HEADING_CLIP, BALL_DIR_HEADING_CLIP) if play else (-0.6, 0.6)
    if not play:
        params = cfg.curriculum["turn_range"].params
        params["velocity_stages"] = DRIBBLE_RATE_STAGES
        params["lin_vel_min"] = BALL_DIR_SPEED[0]
    cfg.terminations["ball_lost"].params["max_dist"] = BALL_DIR_LOST_DIST
    return cfg


MicroduckDribbleRateRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_rate", run_name="dribble_rate", max_iterations=500,
)


# ── Ablation: DribbleDir v2 but the ball reward reads the scaled twist slot (the v1 draft's reward) ───────────
# The other half of "absolute heading or the new reward?": world-fixed goal kept, ONE change — while facing away
# the ball reward asks for a still ball again (pays 2.0 for parking it during a turn), as in commit 3de43e61.
def make_microduck_dribble_dir_slot_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble_dir_env_cfg(play=play)
    cfg.rewards["ball_velocity"].func = microduck_mdp.dribble_ball_velocity_tracking
    return cfg


MicroduckDribbleDirSlotRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="dribble_dir_slot", run_name="dribble_dir_slot", max_iterations=500,
)
