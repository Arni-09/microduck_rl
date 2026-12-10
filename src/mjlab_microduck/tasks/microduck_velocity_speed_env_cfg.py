"""WalkSpeedAvgVx: fine-tune the walker so it follows low/medium forward speeds.

Exam of walk-38250 (2026-11-22): asked 0.1 / 0.2 / 0.3 m/s -> went 0.06 / 0.14 / 0.20 (about 35% slow,
dead zone at 0.1). Cause: track_linear_velocity std = sqrt(0.1) = 0.316 pays exp(-0.01/0.1) = 90%
for standing still at 0.1 m/s, so the policy has no reason to close the last 0.1 m/s.

First try, strict INSTANTANEOUS tracking (task WalkSpeed, run walkspeed-seed1, 2026-12-09) made the walker
~40% SLOWER; that task was removed in the 2026-12 cleanup (code at git tag archive/pre-cleanup). This module
keeps the averaged-speed version, adopted as the walker (walkspeed-avgvx-from-walk38250-s1@299).
Meant to WARM START from ckpts/walk-38250/model_38250.pt with MICRODUCK_WARM_START=1: the inherited curricula
are collapsed to their final stage, because the loaded policy was trained under those conditions.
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


# ── WalkSpeedAvgVx: strict term on the AVERAGED forward speed, walker's term untouched ─────────
# The strict-instant task (run walkspeed-seed1) made the walker ~40% SLOWER. Offline reward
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
