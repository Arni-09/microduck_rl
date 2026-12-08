"""Microduck Pass task — receive a pass from a partner and send it back.

Single-robot PPO against a VIRTUAL partner (2026-12-03). Two robots passing at 1 m+ don't touch each other, so each
one only has to receive and return; the same ONNX then runs on both real robots. A true two-robot MAPPO scene is
out of scope until a scripted two-robot rally with this policy shows passes breaking down because of the other robot.

Episode (8 s, fixed length, no success/ball-lost termination):
  - The partner is a point U(dist) away at bearing U(±bearing) off the robot's heading. A ball rolls from there toward
    the robot's kick spot (14 cm in front once it faces the partner), launch speed back-solved from the sampled
    rolling friction so it arrives at U(arrive_speed) (0 = stops on the spot). mdp.reset_pass_ball.
  - Return target = partner bearing ± 5°: on the real robot this comes from the incoming ball's track (ball memory),
    not from seeing the partner.
  - Reward: the walk recipe + ONE latched payout when the ball first leaves 0.35 m after having been within 0.25 m:
    Gaussian(direction error, 15°) × min(speed / 1 m/s, 1) (mdp.pass_return). Nothing per step for the ball, so
    dribbling it over, slow pushes or re-kicks pay nothing, and no ball_lost termination throws away the rest of
    the walk reward after a good kick (the dribble ball terms would make "never kick" optimal).
  - No trap reward: the ball slows by itself (rolling friction), so paying for slowing it would pay for nothing.

Obs (61D actor / 76D critic, same shapes as the walk → warm start from walk 38250):
  - twist slot = (0, 0, clip(partner bearing − heading, ±1)): the walker reads slot 2 as a turn rate, so it turns to
    face the passer and stops when lined up (mdp.PassCommand). Its normalizer std there is 0.5.
  - head slot = TRUE ball [x, y, 1, 0] in the yaw frame, clipped ±1.5 m (walker head-slot std 0.62 / 0.62 / 0.79 →
    a 0.3–1 m ball is ~1–2σ). The camera model comes later as a warm-started stage with the same shapes.
  - body slot zero-padded (walker std 0.003 there: no partner position in it).
  - critic: true ball pos + in-view (head slot), ball velocity + armed/done latch flags (body slot, scaled).

Head (Filip: train it to look at the ball now, so the camera stage starts with the habit):
  - until HEAD_FREE_IT: head pinned to the dribble look-down pose (inherited head_pose_tracking) — freeing a head
    that's 38% of the mass is an attempt-tax while the kick is still being discovered;
  - from HEAD_FREE_IT: pose terms off, ball_centered on (true geometry in a GC2093 FOV model, ±10%, mount pitch ±3°,
    pays whatever the actor sees) + light neck-velocity penalty — DribbleHead's head setup.

Pass difficulty, step-staged (PASS_STAGES): close, near-straight, slow → wider bearings, faster passes. Each stage
is trained as its own short run and checked before the next (150 → resume to 300 → resume to 600): a resume keeps the
step counter, so the next stage starts with it.

Mirror loss on (DRIBBLE_SYMMETRY_CFG): left/right symmetric task.

WARM START from the walker:
    MICRODUCK_WARM_START=1 uv run train Mjlab-Pass-Flat-MicroDuck --env.scene.num-envs 4096 \\
        --agent.max-iterations 150 --init-checkpoint <walk model_38250.pt>
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_dribble_env_cfg import (
    BALL_CENTERED_STD,
    CAM_PITCH_ERR_DEG,
    GC2093_FOV_H_DEG,
    GC2093_FOV_V_DEG,
    W_BALL_CENTERED,
    W_HEAD_VEL,
    MicroduckDribbleRlCfg,
    make_microduck_dribble_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final
from mjlab_microduck.tasks.symmetry import DRIBBLE_SYMMETRY_CFG

EPISODE_LENGTH_S = 8.0
STEPS = 24  # env steps per iteration

# ── Pass spawn stages (mdp.reset_pass_ball params) ───────────────────────────
PASS_STAGES = [
    {"step": 0,           "dist": (0.3, 0.6), "bearing_deg": 20.0, "arrive_speed": (0.0, 0.2)},
    {"step": 150 * STEPS, "dist": (0.3, 0.8), "bearing_deg": 45.0, "arrive_speed": (0.0, 0.4)},
    {"step": 300 * STEPS, "dist": (0.4, 1.0), "bearing_deg": 90.0, "arrive_speed": (0.0, 0.4)},
]

# Rolling friction DR = the measured launch-speed table's range (mdp.PASS_ROLL_*). Dribble's 0.001 floor is dropped:
# there the sim ball creeps for metres. Re-measure on the real floor (roll the ball, time it).
BALL_ROLLING_FRICTION_RANGE = (0.002, 0.006)

# ── Pass reward ───────────────────────────────────────────────────────────────
# One payout per episode worth ~2 s of the full walk stack (~11/s): enough to be worth a kick, far less than the
# walk reward a fall throws away (up to ~88 over 8 s). Rewards are × dt, so weight = payout / dt.
PASS_PAYOUT = 20.0
PASS_DIR_STD_DEG = 15.0
PASS_SPEED = 1.0          # m/s along the target; BallKick's tuned speed (its kicks reach 5 m)

# ── Head ──────────────────────────────────────────────────────────────────────
HEAD_FREE_IT = 450         # after the ±90° stage (300) has had its own check: one change per boundary
HEAD_POSE_BIAS_W = 3.0    # the walk's final head_pose_bias weight (its ramp is replaced below)


def make_microduck_pass_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_dribble_env_cfg(play=play)  # walk recipe + ball entity (condim 6) + friction DR + head pin
    if not play:
        _collapse_curricula_to_final(cfg)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Dribble ball layer out (see docstring).
    for name in ("ball_proximity", "ball_velocity", "ball_visible"):
        cfg.rewards.pop(name)
    cfg.terminations.pop("ball_lost")
    cfg.events.pop("reset_ball")
    perception = cfg.events.pop("reset_dribble_perception")
    cfg.events["ball_friction"].params["ranges"][2] = BALL_ROLLING_FRICTION_RANGE

    # ── Command: face the passer ──────────────────────────────────────────────
    old = cfg.commands["twist"]
    fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    fields.update(rel_turn_in_place_envs=0.0, resampling_time_range=(1.0e9, 1.0e9))
    cfg.commands["twist"] = microduck_mdp.PassCommandCfg(**fields)

    # ── Obs ───────────────────────────────────────────────────────────────────
    cfg.observations["actor"].terms["head_command"] = ObservationTermCfg(
        func=microduck_mdp.dribble_ball_obs_truth, clip=(-1.5, 1.5),
    )
    cfg.observations["critic"].terms["body_command"].func = microduck_mdp.pass_critic_obs

    # ── Events: ball (after the friction DR, which it reads), then perception (after the ball) ──
    stage0 = {k: v for k, v in PASS_STAGES[-1 if play else 0].items() if k != "step"}
    cfg.events["reset_pass_ball"] = EventTermCfg(func=microduck_mdp.reset_pass_ball, mode="reset", params=stage0)
    perception.params = {"vfov_deg": GC2093_FOV_V_DEG, "hfov_deg": GC2093_FOV_H_DEG, "cam_pitch_deg": CAM_PITCH_ERR_DEG}
    cfg.events["reset_dribble_perception"] = perception

    # ── Rewards ───────────────────────────────────────────────────────────────
    cfg.rewards["pass_return"] = RewardTermCfg(
        func=microduck_mdp.pass_return,
        weight=PASS_PAYOUT / (cfg.decimation * cfg.sim.mujoco.timestep),
        params={"std_deg": PASS_DIR_STD_DEG, "speed": PASS_SPEED},
    )
    cfg.rewards["head_pose_bias"].weight = HEAD_POSE_BIAS_W
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.rewards["ball_centered"] = RewardTermCfg(
        func=microduck_mdp.dribble_ball_centered, weight=0.0, params={"std": BALL_CENTERED_STD},
    )
    cfg.rewards["head_joint_vel"] = RewardTermCfg(func=microduck_mdp.neck_joint_vel_l2, weight=0.0)

    head_free = {"head_pose_tracking": 0.0, "head_pose_bias": 0.0, "ball_centered": W_BALL_CENTERED,
                 "head_joint_vel": W_HEAD_VEL}
    if play:
        for name, w in head_free.items():
            cfg.rewards[name].weight = w
        return cfg

    cfg.curriculum["pass_spawn"] = CurriculumTermCfg(
        func=microduck_mdp.pass_spawn_curriculum, params={"stages": PASS_STAGES},
    )
    for name, w in head_free.items():
        cfg.curriculum[f"head_free_{name}"] = CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={"reward_name": name, "weight_stages": [
                {"step": 0, "weight": cfg.rewards[name].weight}, {"step": HEAD_FREE_IT * STEPS, "weight": w}]},
        )
    return cfg


# Mirror loss (walk's coefficient, ball y negated): the task is left/right symmetric and every dribbler without it
# turned one way better than the other. Watch for hesitation on dead-centre balls (a mirrored state is itself there).
MicroduckPassRlCfg = dataclasses.replace(
    MicroduckDribbleRlCfg, experiment_name="pass", run_name="pass", max_iterations=150,
    algorithm=dataclasses.replace(MicroduckDribbleRlCfg.algorithm, symmetry_cfg=DRIBBLE_SYMMETRY_CFG),
)
