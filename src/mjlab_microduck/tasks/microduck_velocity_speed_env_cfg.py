"""WalkSpeed: fine-tune the walker so it follows low/medium forward speeds.

Exam of walk-38250 (2026-11-22): asked 0.1 / 0.2 / 0.3 m/s -> went 0.06 / 0.14 / 0.20 (about 35% slow,
dead zone at 0.1). Cause: track_linear_velocity std = sqrt(0.1) = 0.316 pays exp(-0.01/0.1) = 90%
for standing still at 0.1 m/s, so the policy has no reason to close the last 0.1 m/s.

Fix (the recipe Dribble2 already proved moves 0.1 m/s): a strict Gaussian (std 0.1, error we still care
about) + the old loose one (keeps a gradient far from the target), same total weight (1.5 + 0.5 = 2.0)
so reward mass and the regularizers' relative strength stay. Angular tracking, command ranges, DR, obs
(61D) and every other reward are the walker's, untouched. Meant to WARM START from
ckpts/walk-38250/model_38250.pt with MICRODUCK_WARM_START=1: the inherited curricula are collapsed to
their final stage, because the loaded policy was trained under those conditions.
"""

import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final

WARM_START = os.environ.get("MICRODUCK_WARM_START") == "1"

LIN_FINE_W, LIN_FINE_STD = 1.5, 0.1
LIN_COARSE_W = 0.5  # the walker's std (sqrt(0.1)) is kept, weight 2.0 -> 0.5


def make_microduck_velocity_speed_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    if WARM_START and not play:
        _collapse_curricula_to_final(cfg)
    old = cfg.rewards["track_linear_velocity"]
    cfg.rewards["track_linear_velocity_coarse"] = dataclasses.replace(
        old, weight=LIN_COARSE_W, params=dict(old.params)
    )
    old.weight, old.params = LIN_FINE_W, {**old.params, "std": LIN_FINE_STD}
    return cfg


MicroduckWalkSpeedRlCfg = dataclasses.replace(
    MicroduckRlCfg, experiment_name="velocity_speed", run_name="velocity_speed",
)


# ── WalkSpeedAvgVx: strict term on the AVERAGED forward speed, walker's term untouched ─────────
# The strict-instant task above (run walkspeed-seed1) made the walker ~40% SLOWER. Offline reward
# audit (walk-38250 at 14 forward commands under the training reward, 2026-12-09): while walking the
# body sways sideways at ~0.17 m/s rms and bobs at 0.07-0.11 m/s; v_x itself swings only 0.02-0.04.
# The instantaneous term counts sway+bob as tracking error, so standing at 0.1 m/s pays MORE tracking
# than walking it perfectly (loose std: 0.90 vs 0.70; strict std 0.1: 0.37 vs 0.03). A term on EMA(v_x)
# ignores sway and bob and charges only the steady shortfall. In the audit, walker + this term picks
# the recorded behaviour closest to the asked speed for every asked 0.05-0.40 m/s (walker alone stands
# up to 0.08 and caps at ~0.2 at asked 0.3).
AVG_VX_W, AVG_VX_STD, AVG_VX_TAU_S = 1.5, 0.05, 0.5


def make_microduck_velocity_speed_avgvx_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    if WARM_START and not play:
        _collapse_curricula_to_final(cfg)
    cfg.rewards["track_lin_vel_x_avg"] = RewardTermCfg(
        func=microduck_mdp.track_lin_vel_x_avg,
        weight=AVG_VX_W,
        params={"command_name": "twist", "std": AVG_VX_STD, "tau_s": AVG_VX_TAU_S},
    )
    return cfg


MicroduckWalkSpeedAvgVxRlCfg = dataclasses.replace(
    MicroduckRlCfg, experiment_name="velocity_speed_avgvx", run_name="velocity_speed_avgvx",
)
