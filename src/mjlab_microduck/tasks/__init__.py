from mjlab_microduck.train_hook import maybe_init_checkpoint, maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()
# `--init-checkpoint <path | hf://bundle>`: resume/warm-start from a shared training bundle
# (checkpoints.py, docs/training_checkpoints.md). A no-op without the flag.
maybe_init_checkpoint()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_velocity_speed_env_cfg import (
    make_microduck_velocity_speed_avgvx_env_cfg,
    MicroduckWalkSpeedAvgVxRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    make_microduck_ball_kick_see_env_cfg,
    make_microduck_ball_kick_aim_env_cfg,
    make_microduck_ball_kick_aim_dirgate_env_cfg,
    make_microduck_ball_kick_reach_env_cfg,
    make_microduck_ball_kick_launch_env_cfg,
    make_microduck_ball_kick_launch_dir_laplace_env_cfg,
    make_microduck_ball_kick_reposition_env_cfg,
    MicroduckBallKickAimRlCfg,
    MicroduckBallKickAimWalkStartRlCfg,
    MicroduckBallKickAimWalkStartDirGateRlCfg,
    MicroduckBallKickReachRlCfg,
    MicroduckBallKickLaunchRlCfg,
    MicroduckBallKickLaunchDirLaplaceRlCfg,
    MicroduckBallKickRepositionRlCfg,
    MicroduckBallKickRlCfg,
    MicroduckBallKickSeeRlCfg,
    MicroduckBallKickLeftRlCfg,
)
from .microduck_pass_env_cfg import make_microduck_pass_env_cfg, MicroduckPassRlCfg
from .microduck_dribble_env_cfg import (
    make_microduck_dribble_env_cfg,
    make_microduck_dribble4_env_cfg,
    make_microduck_dribble_head_env_cfg,
    make_microduck_dribble_dir_env_cfg,
    MicroduckDribbleRlCfg,
    MicroduckDribble4RlCfg,
    MicroduckDribbleHeadRlCfg,
    MicroduckDribbleDirRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .backlash import make_backlash_variant
from .microduck_walk_bump_env_cfg import make_walk_bump_env_cfg, MicroduckWalkBumpRlCfg, MicroduckWalkSpeedAvgVxRoughRlCfg

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Walker speed fine-tune, walker's reward + strict term on the AVERAGED forward speed.
register_mjlab_task(
    task_id="Mjlab-WalkSpeedAvgVx-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_speed_avgvx_env_cfg(),
    play_env_cfg=make_microduck_velocity_speed_avgvx_env_cfg(play=True),
    rl_cfg=MicroduckWalkSpeedAvgVxRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# WalkSpeedAvgVx + robot-robot contact bumps (football falls, card t_946e6f8b).
register_mjlab_task(
    task_id="Mjlab-WalkBump-Flat-MicroDuck",
    env_cfg=make_walk_bump_env_cfg(),
    play_env_cfg=make_walk_bump_env_cfg(play=True),
    rl_cfg=MicroduckWalkBumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# WalkSpeedAvgVx on the velocity recipe's rough terrain (velstand's ingredient; football falls, card t_946e6f8b).
register_mjlab_task(
    task_id="Mjlab-WalkSpeedAvgVx-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_speed_avgvx_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_speed_avgvx_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckWalkSpeedAvgVxRoughRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Same with the LEFT foot (separate run / experiment ball_kick_left). The right task
# follows the module-level KICK_FOOT flag (default "right").
register_mjlab_task(
    task_id="Mjlab-BallKickLeft-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(kick_foot="left"),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True, kick_foot="left"),
    rl_cfg=MicroduckBallKickLeftRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKickSee — right-foot kick that gets a noisy estimate of the ball's offset from its spot
# (head-command slot), trained on wider placement. Warm start from Pollen's ball_kick_right.
register_mjlab_task(
    task_id="Mjlab-BallKickSee-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_see_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_see_env_cfg(play=True),
    rl_cfg=MicroduckBallKickSeeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKickAim — kick-see + an aim input (±15°) + a cost on ball speed across the aimed direction.
# WalkStart twin: half the resets start from recorded walker handover states (rally crouches came from there).
register_mjlab_task(
    task_id="Mjlab-BallKickAim-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_aim_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_aim_env_cfg(play=True),
    rl_cfg=MicroduckBallKickAimRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-BallKickAimWalkStart-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_aim_env_cfg(walk_start=True),
    play_env_cfg=make_microduck_ball_kick_aim_env_cfg(play=True, walk_start=True),
    rl_cfg=MicroduckBallKickAimWalkStartRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# DirGate: WalkStart with the miss priced by a Gaussian direction gate on the kick pay (replaces ball_lateral_speed)
# + the production-model handover bank (kick-aim v2, card t_10eb33e0).
register_mjlab_task(
    task_id="Mjlab-BallKickAimWalkStartDirGate-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_aim_dirgate_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_aim_dirgate_env_cfg(play=True),
    rl_cfg=MicroduckBallKickAimWalkStartDirGateRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Reach: kick the ball from where it is (game kick-start states, rolling balls, ±30 deg aim) at a commanded ball speed
# (the pass input), pay windowed 1 s after the touch (card t_91337096).
register_mjlab_task(
    task_id="Mjlab-BallKickReach-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_reach_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_reach_env_cfg(play=True),
    rl_cfg=MicroduckBallKickReachRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Launch: BallKickReach with the kick scored at its launch (speed vs v* + direction, gate floor 0.1) (card t_cc54e853).
register_mjlab_task(
    task_id="Mjlab-BallKickLaunch-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_launch_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_launch_env_cfg(play=True),
    rl_cfg=MicroduckBallKickLaunchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Launch with a Laplace direction term exp(-|e| / 20 deg): slope at every direction error (Filip 15 Dec).
register_mjlab_task(
    task_id="Mjlab-BallKickLaunchDirLaplace-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_launch_dir_laplace_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_launch_dir_laplace_env_cfg(play=True),
    rl_cfg=MicroduckBallKickLaunchDirLaplaceRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# Reposition: a kick that may step / turn first; aim drawn relative to the reflex direction (curriculum to +-45 deg),
# discount undone up to 1 s, kick latch needs a real strike (card t_d6fe4a7c).
register_mjlab_task(
    task_id="Mjlab-BallKickReposition-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_reposition_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_reposition_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRepositionRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Dribble — walk as commanded while keeping a ball in front, seen through a
# model of the real head camera (ball obs in the head-command slot).
register_mjlab_task(
    task_id="Mjlab-Dribble-Flat-MicroDuck",
    env_cfg=make_microduck_dribble_env_cfg(),
    play_env_cfg=make_microduck_dribble_env_cfg(play=True),
    rl_cfg=MicroduckDribbleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Turn-gate (historical id Dribble4): turning + ball reward gated on following the command; base of DribbleHead / DribbleDir.
register_mjlab_task(
    task_id="Mjlab-Dribble4-Flat-MicroDuck",
    env_cfg=make_microduck_dribble4_env_cfg(),
    play_env_cfg=make_microduck_dribble4_env_cfg(play=True),
    rl_cfg=MicroduckDribble4RlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Dribble with a free head on the GC2093 camera, ball memory with age (from turn-gate @1497).
register_mjlab_task(
    task_id="Mjlab-DribbleHead-Flat-MicroDuck",
    env_cfg=make_microduck_dribble_head_env_cfg(),
    play_env_cfg=make_microduck_dribble_head_env_cfg(play=True),
    rl_cfg=MicroduckDribbleHeadRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Dribble toward a world direction (DribbleBot-style ball-velocity command), from the free-head dribbler.
register_mjlab_task(
    task_id="Mjlab-DribbleDir-Flat-MicroDuck",
    env_cfg=make_microduck_dribble_dir_env_cfg(),
    play_env_cfg=make_microduck_dribble_dir_env_cfg(play=True),
    rl_cfg=MicroduckDribbleDirRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand → robot_allcollisions_backlash.xml, StandUp → robot_groundcontact_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# groundcontact backlash robot — same model as their base task in each case.
_BL_GROUNDCONTACT = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BL_ALLCOLLISIONS = MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# Pass — receive a pass rolled by a virtual partner and send it back (true ball, head freed at it 450), from the walker.
register_mjlab_task(
    task_id="Mjlab-Pass-Flat-MicroDuck",
    env_cfg=make_microduck_pass_env_cfg(),
    play_env_cfg=make_microduck_pass_env_cfg(play=True),
    rl_cfg=MicroduckPassRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
