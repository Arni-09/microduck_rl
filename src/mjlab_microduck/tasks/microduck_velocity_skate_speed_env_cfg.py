"""Two skate tasks where the command is a TARGET SPEED (m/s), not a throttle.

Why: on the roller recipes cmd_x is a throttle and wheel_speed pays
10·|cmd_x|·tanh(wheel spin / 0.3 m/s) over ALL four wheels, contact-blind. So
  - it saturates at ~0.33 m/s and the robot never goes faster,
  - at half throttle moving pays half while costing the same → it stands still,
  - a lifted, freely spinning wheel keeps paying → stepping on wheels earns the
    same as skating (our skate-seed1 run: grounded skate planted half the time).
Both tasks below replace it with wheel_roll_tracking (rim speed of the GROUNDED
skate should equal the commanded speed, Marot et al. 2026) + wheel_slip (a
grounded skate sliding faster than its wheels roll, SKATER 2026), with a speed
curriculum 0–0.3 → 0–0.5 → 0–0.8 m/s and 10% "stand still" commands.

  Mjlab-Velocity-SwizzleSpeed-MicroDuck — the swizzle (both skates down, legs
    mirror), meant to WARM START from the trained swizzle; the base for the ball.
  Mjlab-Velocity-Stride2-MicroDuck — the stride (push off one skate, glide on the
    other) with its stride rewards paid only while the stance skate ROLLS, and
    glide asking only the stance leg to be quiet (it asked all legs → paid 0.003
    for 10k it). From scratch: Pollen's attempts all slid back into the swizzle.
"""

import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_rollers_env_cfg import (
    MicroduckRollersRlCfg,
    make_microduck_velocity_rollers_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_swizzle_env_cfg import (
    MicroduckSwizzleRlCfg,
    make_microduck_velocity_swizzle_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final

WARM_START = os.environ.get("MICRODUCK_WARM_START") == "1"

W_ROLL_TRACKING = 6.0      # main task reward (Marot: 6.0); replaces wheel_speed (10·|cmd|·tanh ≤ 6)
ROLL_TRACKING_STD = 0.25   # m/s
W_WHEEL_SLIP = -5.0        # 0.2 m/s of slip on one skate costs 0.2/step
STANDING_FRACTION = 0.1    # exact-zero commands: stopping must be trained (AGENTS.md)
SPEED_STAGES = [           # forward-only target speed, m/s (iteration × 24 = env steps)
    {"step": 0,         "lin_vel_range": 0.3, "ang_vel_range": 0.0},
    {"step": 1000 * 24, "lin_vel_range": 0.5, "ang_vel_range": 0.0},
    {"step": 2000 * 24, "lin_vel_range": 0.8, "ang_vel_range": 0.0},
]
SENSOR = "feet_ground_contact"
# Stride from scratch: the roller recipe ramps action_rate -1 -> -2 by it 500, a tax on
# exactly the push/swing exploration the stride needs (AGENTS.md: smoothness AFTER skill
# discovery; a community roller racer measured action_rate -21/step vs <= 6 from the
# speed reward). Same end weight, reached later.
STRIDE_ACTION_RATE_STAGES = [
    {"step": 0,         "weight": -0.2},
    {"step": 1500 * 24, "weight": -1.0},
    {"step": 3000 * 24, "weight": -2.0},
]


def _speed_command(cfg: ManagerBasedRlEnvCfg) -> None:
    """Throttle → target speed: rewards, command range, curriculum. Call AFTER any
    curriculum collapse (it adds a fresh curriculum that must start at stage 0)."""
    for name in ("wheel_speed", "braking"):  # throttle-semantics terms
        cfg.rewards.pop(name, None)
    cfg.rewards["wheel_roll_tracking"] = RewardTermCfg(
        func=microduck_mdp.wheel_roll_tracking_reward,
        weight=W_ROLL_TRACKING,
        params={"command_name": "twist", "sensor_name": SENSOR, "std": ROLL_TRACKING_STD},
    )
    cfg.rewards["wheel_slip"] = RewardTermCfg(
        func=microduck_mdp.wheel_slip_cost, weight=W_WHEEL_SLIP, params={"sensor_name": SENSOR},
    )
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, SPEED_STAGES[-1]["lin_vel_range"])
    twist.rel_standing_envs = STANDING_FRACTION
    cfg.curriculum["speed_range"] = CurriculumTermCfg(
        func=microduck_mdp.velocity_command_ranges_curriculum,
        params={
            "command_name": "twist",
            "velocity_stages": SPEED_STAGES,
            "forward_only": True,
            "update_lin_vel_y": False,
            "update_ang_vel_z": False,  # ang_vel_z is the heading-error clip here
        },
    )


def make_microduck_velocity_swizzle_speed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_swizzle_env_cfg(play=play)
    if WARM_START and not play:
        _collapse_curricula_to_final(cfg)  # the swizzle (heading + head) already exists
    _speed_command(cfg)
    return cfg


def make_microduck_velocity_stride2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_rollers_env_cfg(play=play)
    _speed_command(cfg)
    for name in ("single_support", "skating_air_time", "glide"):
        cfg.rewards[name].params["rolling_gate"] = True
    cfg.rewards["glide"].params["stance_leg_only"] = True
    cfg.rewards["action_rate_l2"].weight = STRIDE_ACTION_RATE_STAGES[0]["weight"]
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = STRIDE_ACTION_RATE_STAGES
    return cfg


MicroduckSwizzleSpeedRlCfg = dataclasses.replace(
    MicroduckSwizzleRlCfg, experiment_name="velocity_swizzle_speed", run_name="velocity_swizzle_speed",
)
MicroduckStride2RlCfg = dataclasses.replace(
    MicroduckRollersRlCfg, experiment_name="velocity_stride2", run_name="velocity_stride2",
)


# Speed skater, second try (Mjlab-Velocity-SwizzleSpeed2-MicroDuck). Warm start from
# swizzlespeed-seed1 it 1750: 0.56-0.59 m/s, turns, rolls 91%, BUT asked 0.1/0.2/0.3 it went
# 0.24/0.42/0.46 (std 0.25 paid 73% for a 0.14 m/s miss), and the 0.5 -> 0.8 jump at it 2000
# collapsed it to "0.36 m/s or stand". Fix: strict Gaussian for precision + coarse one so a
# not-yet-reachable target still pays for trying (strict alone would make standing as good),
# and small speed steps from where it already is.
W_ROLL_FINE, ROLL_FINE_STD = 4.0, 0.1
W_ROLL_COARSE, ROLL_COARSE_STD = 2.0, 0.3   # 4 + 2 = the old 6.0 reward mass
SPEED2_STAGES = [
    {"step": 0,         "lin_vel_range": 0.5, "ang_vel_range": 0.0},
    {"step": 750 * 24,  "lin_vel_range": 0.6, "ang_vel_range": 0.0},
    {"step": 1500 * 24, "lin_vel_range": 0.7, "ang_vel_range": 0.0},
]


def make_microduck_velocity_swizzle_speed2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_swizzle_speed_env_cfg(play=play)
    fine = cfg.rewards["wheel_roll_tracking"]
    fine.weight, fine.params["std"] = W_ROLL_FINE, ROLL_FINE_STD
    cfg.rewards["wheel_roll_tracking_coarse"] = dataclasses.replace(
        fine, weight=W_ROLL_COARSE, params={**fine.params, "std": ROLL_COARSE_STD},
    )
    cfg.curriculum["speed_range"].params["velocity_stages"] = SPEED2_STAGES
    cfg.commands["twist"].ranges.lin_vel_x = (0.0, SPEED2_STAGES[-1]["lin_vel_range"])
    return cfg


MicroduckSwizzleSpeed2RlCfg = dataclasses.replace(
    MicroduckSwizzleRlCfg, experiment_name="velocity_swizzle_speed2", run_name="velocity_swizzle_speed2",
)
