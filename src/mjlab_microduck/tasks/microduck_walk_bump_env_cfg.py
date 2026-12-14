"""WalkBump: fine-tune the walker against robot-robot contacts of the football game (card t_946e6f8b).

Diagnosis (scripts/football/game/fall_diag.py, notebook "Falls in the football game"): with avgvx@299 as
the walker, 76-88% of game falls start within 0.5 s of a robot-robot contact (a contact covers only
15-18% of robot-time: ~5x the base rate); the walker alone (no contact, no board) is 1-5%. Robots touch
every ~2 s; per contact the impulse / robot mass is p50 0.1-0.3, p90 0.4-0.9 m/s, held 0.04-0.16 s
(p90 0.2-0.6 s), peak force p90 9-21 N. Most contacts are head-head (low risk), next feet (stepped on /
hooked, ~2-3% fall within 1.5 s); legs and trunk are rarer and riskier. The walker's training push DR
(push_by_setting_velocity, +-0.3 m/s per axis on the whole robot, every 3-6 s) has none of: forces on
one body (a foot can trip, the head tips), held pushes, contact every ~2 s.

This task = WalkSpeedAvgVx (the adopted walker's recipe, unchanged) + `robot_bump` (mdp.py): every
1-3 s a horizontal force pulse on one body, drawn per game contact frequency (head / feet / shins /
trunk), size and length over the measured range. The existing velocity push stays.

Warm start from avgvx@299 with MICRODUCK_WARM_START=1 (curricula collapsed to final, as WalkSpeedAvgVx).
"""

import dataclasses

from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg
from mjlab_microduck.tasks.microduck_velocity_speed_env_cfg import make_microduck_velocity_speed_avgvx_env_cfg

# Body groups and weights ~ share of game contact bouts per own body part (fall_diag.py, scripted vs
# scripted and selector vs hier-dribble on avgvx-guard: head 65-73%, feet 21-42%, shins 7-8%, trunk 3-5%;
# a bout can touch several parts).
BUMP_GROUPS = (
    (("bottom_head_shell", "jaw", "neck_pitch"), 0.55),
    (("ankle_left", "ankle_right"), 0.30),
    (("leg_left", "leg_right"), 0.10),
    (("trunk_base",), 0.05),
)
BUMP_DV_RANGE = (0.05, 0.4)      # m/s = impulse / robot mass; game p50 0.1-0.3, p90 0.4-0.9
BUMP_DURATION_S = (0.03, 0.2)    # game p50 0.04-0.16 s, p90 0.2-0.6 s
BUMP_COOLDOWN_S = (1.0, 3.0)     # game: a contact every ~2 s per robot (3v3)
BUMP_MAX_FORCE = 15.0            # N; game peak horizontal force p90 9-21 N
# Calibration (logs/diag/bump_soak.py, avgvx@299, 512 robots x 30 s, plastic gears; game ~0.1 falls per
# robot-minute): no bumps 0.06/min; dv<=0.3, <=0.15 s, 10 N: 1.1; dv<=0.4, <=0.2 s, 15 N (chosen): 2.6
# (head only 4.0, feet only 1.0); dv<=0.5, <=0.3 s: 3.9; dv<=0.8, <=0.4 s, 20 N: 7.8 (head 12, feet 2.9).
# A pulse here is harsher than a game contact of the same impulse (step force at the body CoM, no
# partner giving way), so the chosen range covers the game's p50-p90, not its tail.


def make_walk_bump_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_velocity_speed_avgvx_env_cfg(play=play, rough=rough)
    cfg.events["robot_bump"] = EventTermCfg(
        func=microduck_mdp.robot_bump,
        mode="step",
        params={
            "groups": BUMP_GROUPS,
            "dv_range": BUMP_DV_RANGE,
            "duration_s": BUMP_DURATION_S,
            "cooldown_s": BUMP_COOLDOWN_S,
            "max_force": BUMP_MAX_FORCE,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    return cfg


MicroduckWalkBumpRlCfg = dataclasses.replace(MicroduckRlCfg, experiment_name="walk_bump", run_name="walk_bump")
# The rough-terrain alternative (Mjlab-WalkSpeedAvgVx-Rough-MicroDuck, registered in tasks/__init__.py):
# WalkSpeedAvgVx unchanged on the velocity recipe's gentle rough terrain, velstand's ingredient (velstand
# falls 5-10x less per game contact than avgvx without any contact DR).
MicroduckWalkSpeedAvgVxRoughRlCfg = dataclasses.replace(
    MicroduckRlCfg, experiment_name="velocity_speed_avgvx_rough", run_name="velocity_speed_avgvx_rough")
