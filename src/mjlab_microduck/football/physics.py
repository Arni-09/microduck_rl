"""Full-physics 3v3 football match in CPU MuJoCo.

Six microducks (robot_groundcontact.xml, attached with prefixes p0_..p5_) and
the 70 mm ball on a walled field. Every robot is driven exactly the way
scripts/infer_policy.py rehearses a deployment:

  - BAM M6 XL330 actuators (one bam.mujoco.MujocoController PER ROBOT, i.e. one
    battery and one voltage sag per robot), all-plastic gears (velstand was
    trained before the metal-gear model, see AGENTS.md),
  - the 3-6 physics-step command delay of training,
  - the deployed low-level policy (velstand.onnx, 61D -> 14, mouth held closed)
    at 50 Hz, physics at 200 Hz,
  - the football policy writes only the twist slot of each robot's command.

Players 0..2 are team 0 (blue, attacks +x), 3..5 team 1 (red, attacks -x).
"""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass

import mujoco
import numpy as np
import onnxruntime as ort

from mjlab_microduck import bam_servos
from mjlab_microduck.football import field as F
from mjlab_microduck.football import walkers

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ROBOT_XML = os.path.join(_REPO, "src/mjlab_microduck/robot/microduck/robot_groundcontact.xml")
DEFAULT_LL_POLICY = walkers.WALKERS["velstand"].walk     # repo-relative


def _load_infer_module():
    """scripts/infer_policy.py holds the deployment-rehearsal constants (BAM params,
    command delay, default pose) locked to training by tests; reuse them verbatim."""
    path = os.path.join(_REPO, "scripts", "infer_policy.py")
    spec = importlib.util.spec_from_file_location("_infer_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IP = _load_infer_module()

TEAM_RGBA = ((0.15, 0.35, 1.0, 1.0), (1.0, 0.15, 0.15, 1.0))
FALL_UP_Z = 0.5        # trunk up-axis z below this (tilt > 60 deg) = fallen


def _quat_rotate_inverse(q, v):
    w, xyz = q[0], q[1:4]
    t = np.cross(xyz, v) * 2
    return v - w * t + np.cross(xyz, t)


def _yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _add_box(body, name, pos, half, rgba, collide=True):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = pos
    g.size = half
    g.rgba = rgba
    if not collide:
        g.contype = 0
        g.conaffinity = 0
    return g


def build_spec(n_players: int, walls: bool = True, pitch: F.Pitch = F.DEFAULT_PITCH) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    wb = spec.worldbody

    # Pitch and lighting.
    tex = spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.16, 0.5, 0.2], rgb2=[0.14, 0.45, 0.18], width=300, height=300)
    mat = spec.add_material(name="grass", texrepeat=[12, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grass"
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [pitch.L2 + 0.6, pitch.W2 + 0.5, 0.05]
    floor.material = "grass"
    light = wb.add_light()
    light.pos = [0, 0, 4]
    light.dir = [0, 0, -1]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    L2, W2, G2, D, H, T = pitch.L2, pitch.W2, pitch.goal_w / 2, pitch.goal_depth, pitch.wall_h, pitch.wall_t
    white, grey = [1, 1, 1, 1], [0.85, 0.85, 0.85, 1]
    # Field lines (visual only, 1 mm proud of the floor).
    lw = 0.01
    for nm, pos, half in (
        ("line_side_p", [0, W2, 0.001], [L2, lw, 0.001]),
        ("line_side_n", [0, -W2, 0.001], [L2, lw, 0.001]),
        ("line_goal_p", [L2, 0, 0.001], [lw, W2, 0.001]),
        ("line_goal_n", [-L2, 0, 0.001], [lw, W2, 0.001]),
        ("line_mid", [0, 0, 0.001], [lw, W2, 0.001]),
    ):
        _add_box(wb, nm, pos, half, white, collide=False)
    # Boards: long sides, and the goal-line boards either side of each mouth.
    seg = (W2 - G2) / 2
    if not walls:
        floor.size = [8, 8, 0.05]
    _wall = _add_box if walls else (lambda *a, **k: None)
    _wall(wb, "wall_side_p", [0, W2 + T / 2, H / 2], [L2 + D + T, T / 2, H / 2], grey)
    _wall(wb, "wall_side_n", [0, -W2 - T / 2, H / 2], [L2 + D + T, T / 2, H / 2], grey)
    for sx in (1, -1):
        for sy in (1, -1):
            _wall(wb, f"wall_end_{sx}{sy}", [sx * (L2 + T / 2), sy * (G2 + seg), H / 2],
                     [T / 2, seg, H / 2], grey)
        # Goal box: back and two sides. Team colour = the team DEFENDING it.
        col = list(TEAM_RGBA[0] if sx < 0 else TEAM_RGBA[1])
        _wall(wb, f"goal_back_{sx}", [sx * (L2 + D + T / 2), 0, H / 2], [T / 2, G2 + T, H / 2], col)
        for sy in (1, -1):
            _wall(wb, f"goal_side_{sx}{sy}", [sx * (L2 + D / 2), sy * (G2 + T / 2), H / 2],
                     [D / 2, T / 2, H / 2], col)

    # Ball.
    ball = wb.add_body()
    ball.name = "ball"
    ball.pos = [0, 0, F.BALL_R]
    ball.add_freejoint().name = "ball_free"
    ball.mass = F.BALL_MASS
    ball.inertia = [2 / 3 * F.BALL_MASS * F.BALL_R**2] * 3
    ball.ipos = [0, 0, 0]
    ball.explicitinertial = True
    bg = ball.add_geom()
    bg.name = "ball_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.size = [F.BALL_R, 0, 0]
    bg.rgba = [1, 0.55, 0, 1]
    # BallKick's ball.xml friction, but with condim 6 so rolling resistance acts
    # (condim 3 ignores it and the ball rolls forever): mu_roll 0.002 m gives
    # ~0.35 m/s^2 of rolling deceleration, a hollow ball on carpet.
    bg.friction = [0.5, 0.005, 0.002]
    bg.condim = 6

    # Robots.
    for i in range(n_players):
        rs = mujoco.MjSpec.from_file(ROBOT_XML)
        frame = wb.add_frame()
        frame.pos = [0, 0, 0]
        spec.attach(rs, prefix=f"p{i}_", frame=frame)
        trunk = spec.body(f"p{i}_trunk_base")
        team = 0 if i < n_players // 2 else 1
        # Team marker: a visual disc above the head (no collision, no mass).
        bib = trunk.add_geom()
        bib.name = f"p{i}_bib"
        bib.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        bib.size = [0.05, 0.004, 0]
        bib.pos = [0, 0, 0.16]
        bib.rgba = list(TEAM_RGBA[team])
        bib.contype = 0
        bib.conaffinity = 0
        bib.density = 0
        bib.group = 1
    return spec


@dataclass
class PhysicsCfg:
    n_per_team: int = F.N_PER_TEAM
    ll_policy: str = DEFAULT_LL_POLICY
    vin_range: tuple = IP.BAM_VIN_RANGE      # per-robot battery voltage, sampled at reset
    vin_drop_gain: float = 0.1
    command_delay: bool = True
    seed: int = 0
    kickoff_noise: float = 0.05              # m, position noise of the kickoff formation
    walls: bool = True                       # False: open floor (calibration)
    n_players: int | None = None             # override 2 * n_per_team (calibration)
    pitch: F.Pitch = F.DEFAULT_PITCH


class VecBam:
    """BAM M6 XL330 actuators of ALL robots in one vectorized update.

    Same math as bam.mujoco.MujocoController (elementwise, so it broadcasts over a
    (robots, joints) array), with two deliberate differences:
      - each robot has its own battery: vin (R, 1) and load-dependent sag from the
        sum of ITS joints' torques (one controller per robot did the same, 6x slower);
      - the joint-friction constraint force is matched to joints by DOF id, as in
        training (bam.mjlab.BamActuator: efc_id of a friction constraint IS the DOF
        index). MujocoController compares efc_id with JOINT ids, which on a model
        with free joints picks up another joint's friction force.
    """

    def __init__(self, carrier, model, data, act_names, vin_drop_gain, vin_min):
        self.bam = carrier
        self.model, self.data = model, data
        self.act_idx = np.array([[model.actuator(n).id for n in names] for names in act_names])
        jids = model.actuator_trnid[self.act_idx, 0]
        self.qidx = model.jnt_qposadr[jids]
        self.didx = model.jnt_dofadr[jids]
        model.dof_armature[self.didx] = np.broadcast_to(carrier.actuator.get_extra_inertia(), self.didx.shape)
        mujoco.mj_setConst(model, data)
        R, J = self.act_idx.shape
        self.vin = np.full((R, 1), 7.4)
        self.gain, self.vin_min = vin_drop_gain, vin_min
        self.q_target = np.zeros((R, J))
        self.prev_torque = np.zeros((R, J))
        self._fr = np.zeros(model.nv)

    def reset(self, qpos):
        self.q_target = qpos[self.qidx].copy()
        self.prev_torque[:] = 0.0

    def update(self):
        d, act = self.data, self.bam.actuator
        q, dq = d.qpos[self.qidx], d.qvel[self.didx]
        vin = self.vin
        if self.gain:
            vin = np.maximum(vin - self.gain * np.abs(self.prev_torque).sum(1, keepdims=True), self.vin_min)
        vin_orig = act.vin
        act.vin = vin
        torque = act.compute_torque(act.compute_control(self.q_target, q, dq, 0.005), True, q, dq)
        act.vin = vin_orig
        self.prev_torque = torque
        d.ctrl[self.act_idx] = torque
        ext = -d.qfrc_bias[self.didx] + d.qfrc_constraint[self.didx]
        n = d.nefc
        if n:
            sel = d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
            self._fr[:] = 0.0
            np.add.at(self._fr, d.efc_id[:n][sel], d.efc_force[:n][sel])
            ext = ext - self._fr[self.didx]
        fl, damp = self.bam.compute_frictions(d.qfrc_actuator[self.didx], ext, dq)
        self.model.dof_frictionloss[self.didx] = fl
        self.model.dof_damping[self.didx] = np.broadcast_to(damp, self.didx.shape)


class VecDelay:
    """infer_policy.BamCommandDelay for all robots: every physics step the target
    reaching each robot's firmware is `lag` steps old, lag ~ U[min, max] redrawn
    per robot per step (mjlab delay_min_lag / delay_max_lag)."""

    def __init__(self, R, J, min_lag, max_lag, rng):
        self.min_lag, self.max_lag, self.rng = min_lag, max_lag, rng
        self.hist = np.zeros((R, max_lag + 1, J))
        self.command = np.zeros((R, J))

    def reset(self, target):
        self.command[:] = target
        self.hist[:] = target[:, None, :]

    def apply(self, bam):
        self.hist[:, :-1] = self.hist[:, 1:]
        self.hist[:, -1] = self.command
        lag = self.rng.integers(self.min_lag, self.max_lag + 1, size=len(self.hist))
        bam.q_target = self.hist[np.arange(len(self.hist)), -1 - lag]


def _batched_onnx(path, so):
    """Load an ONNX whose batch dim is fixed to 1 with a symbolic batch dim."""
    import onnx
    m = onnx.load(path)
    for t in list(m.graph.input) + list(m.graph.output):
        t.type.tensor_type.shape.dim[0].dim_param = "N"
    return ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])


class FootballPhysics:
    def __init__(self, cfg: PhysicsCfg = PhysicsCfg()):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.n = cfg.n_players or 2 * cfg.n_per_team
        spec = build_spec(self.n, walls=cfg.walls, pitch=cfg.pitch)

        # BAM actuators: convert every robot's position actuators into torque motors
        # (bam.mjlab.BamActuator.edit_spec / infer_policy.load_mujoco_with_bam).
        # All-plastic gears: velstand predates the metal-gear servo model.
        self._robot_acts = []
        carrier = joint_models = None
        for i in range(self.n):
            pre = f"p{i}_"
            acts = [a for a in spec.actuators if a.name.startswith(pre)
                    and not a.target.removeprefix(pre).startswith("passive_")]
            if carrier is None:
                bam_model = IP.load_bam_model(IP.BAM_KP_FW, 7.4, IP.BAM_MAX_CURRENT)
                plastic = os.environ.get("MICRODUCK_PLASTIC_GEARS", "").lower() in ("1", "true", "yes")
                per_joint = () if plastic else IP.BAM_PER_JOINT_MOTORS
                carrier, joint_models, _ = bam_servos.resolve_joint_models(
                    [a.target.removeprefix(pre) for a in acts], IP.BAM_MOTOR_NAME, IP.BAM_MODEL, per_joint,
                    default_model=bam_model)
                force_limit = max(IP.BAM_VIN_RANGE[1] * m.kt.value / m.R.value for m in joint_models)
                carrier.actuator.kp = bam_model.actuator.kp
                carrier.actuator.vin = 7.4
                carrier.actuator.max_current = bam_model.actuator.max_current
                # (R, J) parameter arrays: compute_frictions adds in place onto a
                # parameter-shaped array, so per-joint (J,) arrays cannot broadcast.
                bam_servos.vectorize_parameters(
                    carrier, joint_models, convert=lambda v: np.tile(np.asarray(v, float), (self.n, 1)))
            for a in acts:
                a.set_to_motor()
                a.forcelimited = True
                a.forcerange = (-force_limit, force_limit)
                a.ctrllimited = False
                a.gear = [1.0, 0, 0, 0, 0, 0]
                j = spec.joint(a.target)
                j.damping = np.zeros((3, 1))
                j.frictionloss = 0.0
                j.solref_friction = IP.BAM_STIFF_SOLREF_FRICTION
                j.solimp_friction = IP.BAM_STIFF_SOLIMP_FRICTION
            self._robot_acts.append([a.name for a in acts])

        self.model = spec.compile()
        self.model.opt.timestep = 0.005
        self.data = mujoco.MjData(self.model)
        self.bam = VecBam(carrier, self.model, self.data, self._robot_acts,
                          cfg.vin_drop_gain, IP.BAM_VIN_MIN)
        J = len(self._robot_acts[0])
        self.delay = (VecDelay(self.n, J, IP.BAM_DELAY_MIN_LAG, IP.BAM_DELAY_MAX_LAG, self.rng)
                      if cfg.command_delay else None)

        # Low-level policy (legacy 61D -> 14: the mouth is held closed), batched over robots.
        # ONNX runs in onnxruntime (the reference path the bare-agent results used); an
        # rsl_rl checkpoint runs as a CPU torch module (football/walkers.py). No get-up
        # policy on the CPU path: it is the parity reference, the GPU game has it.
        ll_path = walkers.repo_path(cfg.ll_policy)
        if ll_path.endswith(".onnx"):
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1      # many matches run in parallel worker processes
            so.inter_op_num_threads = 1
            sess = _batched_onnx(ll_path, so)
            n_act = int(sess.get_outputs()[0].shape[-1])
            assert n_act == 14, f"expected a legacy 61D->14 walker, got {n_act} actions"
            ll_in, ll_out = sess.get_inputs()[0].name, sess.get_outputs()[0].name
            self._ll_fn = lambda o: sess.run([ll_out], {ll_in: o})[0]
        else:
            import torch
            net = walkers.load_policy(ll_path)
            self._ll_fn = lambda o: net(torch.as_tensor(o)).numpy()

        m = self.model
        self.mouth_target = IP.MOUTH_CLOSED
        names0 = self._robot_acts[0]
        self.pol_cols = np.array([k for k, nm in enumerate(names0) if nm != "p0_mouth"])
        self.mouth_col = names0.index("p0_mouth")
        self.idx = []
        for i in range(self.n):
            pre = f"p{i}_"
            fj = m.joint(pre + "trunk_base_freejoint")
            self.idx.append(dict(
                fq=int(fj.qposadr[0]), fv=int(fj.dofadr[0]),
                gyro=int(m.sensor_adr[m.sensor(pre + "imu_ang_vel").id]),
                trunk=m.body(pre + "trunk_base").id,
            ))
        self.pq = self.bam.qidx[:, self.pol_cols]          # (R, 14) policy-joint qpos addresses
        self.pv = self.bam.didx[:, self.pol_cols]
        self.mouth_q = self.bam.qidx[:, self.mouth_col]
        self.fq = np.array([ix["fq"] for ix in self.idx])
        self.gyro = np.array([ix["gyro"] for ix in self.idx])[:, None] + np.arange(3)
        self.default_pose = np.array(
            [IP.DEFAULT_POSE_BY_NAME[nm.removeprefix("p0_")] for nm in names0 if nm != "p0_mouth"],
            dtype=np.float32)
        bj = m.joint("ball_free")
        self.ball_q, self.ball_v = int(bj.qposadr[0]), int(bj.dofadr[0])
        self.ball_body = m.body("ball").id
        self.last_action = np.zeros((self.n, 14), dtype=np.float32)
        self.twist = np.zeros((self.n, 3), dtype=np.float32)
        self.prev_xy = np.zeros((self.n, 2))
        self.vel_est = np.zeros((self.n, 2))
        self.time = 0.0

    # ------------------------------------------------------------------ reset
    def reset(self, players=None, ball=(0.0, 0.0), ball_vel=(0.0, 0.0)):
        """players: (n, 3) array of (x, y, yaw); default = kickoff formation + noise."""
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        if players is None:
            players = self.kickoff_positions()
        for i in range(self.n):
            ix = self.idx[i]
            x, y, yaw = players[i]
            d.qpos[ix["fq"]:ix["fq"] + 3] = [x, y, 0.125]
            d.qpos[ix["fq"] + 3:ix["fq"] + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qpos[self.pq] = self.default_pose
        d.qpos[self.mouth_q] = self.mouth_target
        self.bam.vin[:, 0] = self.rng.uniform(*self.cfg.vin_range, size=self.n)
        self.bam.reset(d.qpos)
        tgt = self._full_targets(np.broadcast_to(self.default_pose, (self.n, 14)))
        self.bam.q_target = tgt.copy()
        if self.delay is not None:
            self.delay.reset(tgt)
        d.qpos[self.ball_q:self.ball_q + 3] = [ball[0], ball[1], F.BALL_R]
        d.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        d.qvel[self.ball_v:self.ball_v + 2] = ball_vel
        mujoco.mj_forward(self.model, d)
        self.last_action[:] = 0
        self.twist[:] = 0
        self.prev_xy = np.array([d.qpos[ix["fq"]:ix["fq"] + 2] for ix in self.idx])
        self.vel_est[:] = 0
        self.time = 0.0

    def kickoff_positions(self):
        out = []
        for team in (0, 1):
            for (x, y, yaw) in F.kickoff_formation(self.cfg.n_per_team, self.cfg.pitch):
                nx, ny = self.rng.normal(0, self.cfg.kickoff_noise, 2)
                nyaw = self.rng.normal(0, 0.15)
                if team == 0:
                    out.append((x + nx, y + ny, yaw + nyaw))
                else:   # mirror through the centre spot (180 deg rotation)
                    out.append((-x + nx, -y + ny, yaw + math.pi + nyaw))
        return np.array(out)

    def _full_targets(self, pol_targets):
        """(R, 14) policy-joint targets -> (R, 15) actuator targets (mouth held)."""
        full = np.empty((self.n, len(self._robot_acts[0])))
        full[:, self.pol_cols] = pol_targets
        full[:, self.mouth_col] = self.mouth_target
        return full

    # ------------------------------------------------------------- low level
    def _ll_obs(self):
        d = self.data
        quats = d.qpos[self.fq[:, None] + np.arange(3, 7)]            # (R, 4) wxyz
        w, xyz = quats[:, :1], quats[:, 1:]
        g = np.array([0.0, 0.0, -1.0])
        t = 2 * np.cross(xyz, g)
        pg = g - w * t + np.cross(xyz, t)                              # quat_rotate_inverse
        cmd = np.zeros((self.n, 13), dtype=np.float32)
        cmd[:, :3] = self.twist
        return np.concatenate([
            d.sensordata[self.gyro], pg, d.qpos[self.pq] - self.default_pose, d.qvel[self.pv],
            self.last_action, cmd], axis=1).astype(np.float32)

    def ll_step(self):
        """One 50 Hz low-level step: velstand on every robot, then 4 physics steps."""
        a = self._ll_fn(self._ll_obs())
        self.last_action[:] = a
        tgt = self._full_targets(self.default_pose + a)
        if self.delay is not None:
            self.delay.command = tgt
        else:
            self.bam.q_target = tgt
        for _ in range(4):
            if self.delay is not None:
                self.delay.apply(self.bam)
            self.bam.update()
            mujoco.mj_step(self.model, self.data)
        self.time += 0.02

    def hl_step(self, twists, n_ll=F.LL_PER_HL, callback=None):
        """Hold body-frame twists (n, 3) for one high-level period. Returns the goal
        event (+1 team 0 scored, -1 team 1 scored, 0 none), checked every 20 ms."""
        self.twist[:] = np.asarray(twists, dtype=np.float32)
        goal = 0
        for _ in range(n_ll):
            self.ll_step()
            if callback is not None:
                callback(self)
            b = self.data.qpos[self.ball_q:self.ball_q + 2]
            goal = F.goal_scored(b[0], b[1], self.cfg.pitch)
            if goal:
                break
        xy = np.array([self.data.qpos[ix["fq"]:ix["fq"] + 2] for ix in self.idx])
        self.vel_est = (xy - self.prev_xy) / (0.02 * n_ll)
        self.prev_xy = xy
        return goal

    # ------------------------------------------------------------------ state
    def state(self):
        """World-frame game state, the same dict the abstract trainer produces."""
        d = self.data
        pos = np.zeros((self.n, 2))
        yaw = np.zeros(self.n)
        up = np.zeros(self.n)
        for i, ix in enumerate(self.idx):
            pos[i] = d.qpos[ix["fq"]:ix["fq"] + 2]
            q = d.qpos[ix["fq"] + 3:ix["fq"] + 7]
            yaw[i] = _yaw_of(q)
            up[i] = -_quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))[2]
        return dict(
            pos=pos, yaw=yaw, vel=self.vel_est.copy(), fallen=(up < FALL_UP_Z),
            ball_pos=d.qpos[self.ball_q:self.ball_q + 2].copy(),
            ball_vel=d.qvel[self.ball_v:self.ball_v + 2].copy(),
        )

    def trunk_z(self, i):
        return float(self.data.qpos[self.idx[i]["fq"] + 2])
