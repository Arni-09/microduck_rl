"""Full-physics 3v3 football on the GPU: MuJoCo Warp, thousands of matches at once.

This is a port of football/physics.py (CPU MuJoCo, one match per process) and
must stay behaviourally equivalent to it. Every world holds the SAME compiled
model the CPU version builds (six microducks + ball + walls, BAM motor-mode
actuators, armature, stiff friction constraints): FootballPhysics() is
constructed once on the CPU and its MjModel is handed to mjlab's Simulation.

Per physics step (200 Hz), exactly as physics.py / scripts/infer_policy.py:
  1. command delay: each robot's firmware sees the target from `lag` steps ago,
     lag ~ U{3..6} redrawn per robot per step;
  2. BAM M6 XL330 (all-plastic gears) in torch: firmware P-control -> voltage ->
     DC-motor torque, per-robot battery with load-dependent sag; then the BAM
     friction budget written into the per-world dof_frictionloss. The friction
     math is a literal torch port of bam.model.Model.compute_frictions (the CPU
     path), including its sign-gated quadratic term;
  3. mjwarp step.
Per low-level step (50 Hz): the walker (default velstand, the deployed 61D -> 14
ONNX, loaded into an equivalent torch MLP; any walker of football/walkers.py) on
all robots of all worlds in one batch, plus an optional get-up policy.

Tensors are (W, ...) over worlds; robots are (W, R) with R = 6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football import walkers
from mjlab_microduck.football.physics import FALL_UP_Z, IP, FootballPhysics, PhysicsCfg

_FRICTION_DOF = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)


@dataclass
class GpuPhysicsCfg:
    num_worlds: int = 1024
    device: str = "cuda:0"
    n_per_team: int = F.N_PER_TEAM
    n_players: int | None = None          # override 2 * n_per_team (calibration)
    walls: bool = True
    walker: str = "velstand"              # walkers.WALKERS name, a WalkerSpec, or a 61D->14 policy file
    pitch: F.Pitch = F.DEFAULT_PITCH
    vin_range: tuple = IP.BAM_VIN_RANGE
    vin_drop_gain: float = 0.1
    command_delay: bool = True
    kickoff_noise: float = 0.05
    seed: int = 0
    # Solver: Newton. velstand was trained in mjlab's velocity env with 10 / 20
    # iterations; the CPU match uses MuJoCo's 100 / 50. Both track the CPU match
    # equally closely (scripts/football/game/gpu_parity.py) and 10 / 20 is 25% faster.
    iterations: int = 10
    ls_iterations: int = 20
    # Iterative line search matches CPU MuJoCo's exact Newton line search and is faster than
    # mjlab's default ls_parallel=True at large W (bandwidth-bound when evaluating all ls_iterations).
    ls_parallel: bool = False
    nconmax: int | None = None            # contacts/world (None -> scales with robot count: 96 for 3v3)
    njmax: int | None = None              # constraint rows/world (None -> scales with robot count: 640 for 3v3)


# velstand.onnx as a torch module (the walker loader handles any 61D -> 14 walker).
TorchVelstand = walkers.MlpPolicy.from_onnx


class TorchBam:
    """BAM M6 actuators of every robot of every world, (W, R, J) tensors.

    Mirrors physics.VecBam (itself bam.mujoco.MujocoController, vectorized):
    one battery per robot with sag vin - gain * sum|tau_prev|, floored at vin_min."""

    def __init__(self, carrier, cpu: FootballPhysics, W, device):
        act, mdl = carrier.actuator, carrier
        t = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=torch.float32, device=device)
        # Parameters are (R, J) numpy arrays on the CPU carrier (vectorize_parameters).
        p = lambda name: t(getattr(mdl, name).value)
        self.kt, self.R = p("kt"), p("R")
        self.friction_base = p("friction_base")
        self.flags = dict(directional=mdl.directional, stribeck=mdl.stribeck,
                          load_dependent=mdl.load_dependent, quadratic=mdl.quadratic)
        names = ["friction_stribeck", "load_friction_external", "load_friction_motor",
                 "load_friction_external_stribeck", "load_friction_motor_stribeck",
                 "load_friction_external_quad", "load_friction_motor_quad", "load_friction_base",
                 "load_friction_stribeck", "dtheta_stribeck", "alpha", "friction_viscous"]
        self.par = {n: p(n) for n in names if hasattr(mdl, n)}
        self.kp = float(act.kp)
        self.error_gain = float(act.error_gain)
        self.max_pwm = float(act.max_pwm)
        assert act.max_current is None
        self.dt = 0.005
        R, J = cpu.bam.act_idx.shape
        self.vin = torch.full((W, R, 1), 7.4, device=device)
        self.prev_torque = torch.zeros((W, R, J), device=device)
        self.q_target = torch.zeros((W, R, J), device=device)

    def torque(self, q_target, q, dq, vin_drop_gain, vin_min):
        vin = self.vin
        if vin_drop_gain:
            vin = torch.clamp(vin - vin_drop_gain * self.prev_torque.abs().sum(-1, keepdim=True), min=vin_min)
        duty = torch.clamp((q_target - q) * self.kp * self.error_gain, -self.max_pwm, self.max_pwm)
        volts = vin * duty
        tau = self.kt * volts / self.R - self.kt ** 2 * dq / self.R
        self.prev_torque = tau
        return tau

    def frictions(self, motor_torque, external_torque, dtheta):
        """Literal port of bam.model.Model.compute_frictions (numpy -> torch)."""
        P, f = self.par, self.flags
        if f["directional"]:
            gearbox = torch.abs(external_torque * P["load_friction_external"] - motor_torque * P["load_friction_motor"])
            if f["stribeck"]:
                gearbox_s = torch.abs(external_torque * P["load_friction_external_stribeck"]
                                      - motor_torque * P["load_friction_motor_stribeck"])
        else:
            gearbox = torch.abs(external_torque - motor_torque)
        if f["stribeck"]:
            sc = torch.exp(-(torch.abs(dtheta / P["dtheta_stribeck"]) ** P["alpha"]))
        fl = self.friction_base + torch.zeros_like(motor_torque)
        if f["load_dependent"]:
            fl = fl + (gearbox if f["directional"] else P["load_friction_base"] * gearbox)
        if f["stribeck"]:
            fl = fl + sc * P["friction_stribeck"]
            if f["load_dependent"]:
                if f["directional"]:
                    fl = fl + gearbox_s * sc
                else:
                    fl = fl + P["load_friction_stribeck"] * gearbox * sc
                if f["quadratic"]:
                    enable = (torch.sign(external_torque) != torch.sign(motor_torque)).float()
                    d_motor = (torch.abs(external_torque) < torch.abs(motor_torque)).float()
                    d_ext = (torch.abs(external_torque) > torch.abs(motor_torque)).float()
                    g2m = P["load_friction_external_quad"] * torch.abs(external_torque) ** 2
                    g2e = P["load_friction_motor_quad"] * torch.abs(motor_torque) ** 2
                    fl = fl + sc * (d_motor * g2m + d_ext * g2e) * enable
        return fl, P["friction_viscous"]


class GpuFootballPhysics:
    def __init__(self, cfg: GpuPhysicsCfg = GpuPhysicsCfg()):
        import warp as wp
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        self.cfg = cfg
        dev = self.device = torch.device(cfg.device)
        self.W = W = cfg.num_worlds
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(cfg.seed)
        # The CPU match builds the model (scene + BAM spec edits + armature) and all
        # the index maps; reuse it verbatim so both simulate the same thing.
        self.walker = walkers.resolve_walker(cfg.walker)
        self.cpu = cpu = FootballPhysics(PhysicsCfg(
            n_per_team=cfg.n_per_team, ll_policy=self.walker.walk, walls=cfg.walls,
            n_players=cfg.n_players, seed=cfg.seed, pitch=cfg.pitch))
        self.n = R = cpu.n
        mjm = cpu.model
        # Viscous BAM friction is a constant: write it once into the shared model.
        fv = np.asarray(cpu.bam.bam.friction_viscous.value, dtype=np.float64)
        mjm.dof_damping[cpu.bam.didx] = np.broadcast_to(fv, cpu.bam.didx.shape)
        mjm.dof_frictionloss[cpu.bam.didx] = np.broadcast_to(
            np.asarray(cpu.bam.bam.friction_base.value, dtype=np.float64), cpu.bam.didx.shape)
        # qpos0 stacks all robots at the origin (148 overlapping contacts, which
        # overflows the per-world contact pool when mjwarp copies the initial data).
        # Spread them out: reset() overwrites every robot's pose anyway. FREE joints
        # only: for hinges qpos0 is the reference angle (rotation = qpos - qpos0),
        # so touching it would bend every joint.
        for i, fq0 in enumerate(cpu.fq):
            mjm.qpos0[fq0:fq0 + 3] = [0.5 * i - 1.25, 0.6, 0.125]
            mjm.qpos0[fq0 + 3:fq0 + 7] = [1, 0, 0, 0]
        integ = {0: "euler", 3: "implicitfast"}[int(mjm.opt.integrator)]
        nconmax = cfg.nconmax if cfg.nconmax is not None else max(32, 16 * R)
        njmax = cfg.njmax if cfg.njmax is not None else max(160, ((106 * R + 31) // 32) * 32)
        scfg = SimulationCfg(
            nconmax=nconmax, njmax=njmax, ls_parallel=cfg.ls_parallel,
            mujoco=MujocoCfg(timestep=0.005, integrator=integ, cone="pyramidal", solver="newton",
                             iterations=cfg.iterations, ls_iterations=cfg.ls_iterations))
        self.sim = Simulation(num_envs=W, cfg=scfg, model=mjm, device=str(dev))
        self.sim.expand_model_fields(("dof_frictionloss",))
        wd, wm = self.sim.wp_data, self.sim.wp_model
        T = wp.to_torch
        self.qpos, self.qvel, self.ctrl = T(wd.qpos), T(wd.qvel), T(wd.ctrl)
        self.qfrc_bias, self.qfrc_constraint, self.qfrc_actuator = T(wd.qfrc_bias), T(wd.qfrc_constraint), T(wd.qfrc_actuator)
        self.sensordata = T(wd.sensordata)
        self.efc_type, self.efc_id, self.efc_force = T(wd.efc.type), T(wd.efc.id), T(wd.efc.force)
        self.nefc = T(wd.nefc)
        self.dof_frictionloss = T(wm.dof_frictionloss)
        assert self.dof_frictionloss.shape == (W, mjm.nv) and (W == 1 or self.dof_frictionloss.stride(0) != 0)
        self.nv = mjm.nv
        self._ncon = T(wd.ncon) if hasattr(wd, "ncon") else None

        li = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=dev)
        self.qidx, self.didx = li(cpu.bam.qidx), li(cpu.bam.didx)          # (R, J)
        self.act_idx = li(cpu.bam.act_idx)
        self.pq, self.pv = li(cpu.pq), li(cpu.pv)                          # (R, 14)
        self.mouth_q = li(cpu.mouth_q)
        self.fq = li(cpu.fq)                                               # (R,)
        self.gyro = li(cpu.gyro)                                           # (R, 3)
        self.pol_cols, self.mouth_col = li(cpu.pol_cols), int(cpu.mouth_col)
        self.ball_q, self.ball_v = int(cpu.ball_q), int(cpu.ball_v)
        self.default_pose = torch.as_tensor(cpu.default_pose, device=dev)
        self.mouth_target = float(cpu.mouth_target)
        self.J = self.qidx.shape[1]
        self.qpos0 = torch.as_tensor(mjm.qpos0, dtype=torch.float32, device=dev)

        self.bam = TorchBam(cpu.bam.bam, cpu, W, dev)
        self.ll = walkers.load_policy(self.walker.walk).to(dev)
        # Optional get-up policy: runs a robot while it leans past getup_on_deg, until it
        # is back under getup_off_deg (hysteresis); zero command block meanwhile.
        self.getup = walkers.load_policy(self.walker.getup).to(dev) if self.walker.getup else None
        self._cos_on = math.cos(math.radians(self.walker.getup_on_deg))
        self._cos_off = math.cos(math.radians(self.walker.getup_off_deg))
        self.recovering = torch.zeros((W, R), dtype=torch.bool, device=dev)
        self.recover_steps = torch.zeros((W, R), device=dev)    # 50 Hz steps run by the get-up policy
        # Unstick state (WalkerSpec.getup_max_s; unused when it is None): consecutive get-up
        # steps, remaining walker-only steps after a timed-out bout, number of unsticks.
        self.getup_run = torch.zeros((W, R), dtype=torch.long, device=dev)
        self.unstick_left = torch.zeros((W, R), dtype=torch.long, device=dev)
        self.unsticks = torch.zeros((W, R), device=dev)
        # Optional per-robot controller (football/options.py: skills as options). None = every
        # robot runs the walker (+ get-up) on the HL twist, exactly the original game.
        self.option_layer = None
        self.min_lag, self.max_lag = IP.BAM_DELAY_MIN_LAG, IP.BAM_DELAY_MAX_LAG
        self.hist = torch.zeros((W, R, self.max_lag + 1, self.J), device=dev)
        self.command = torch.zeros((W, R, self.J), device=dev)
        self.last_action = torch.zeros((W, R, 14), device=dev)
        self.twist = torch.zeros((W, R, 3), device=dev)
        self.prev_xy = torch.zeros((W, R, 2), device=dev)
        self.vel_est = torch.zeros((W, R, 2), device=dev)
        self._ar_w = torch.arange(W, device=dev)
        self._fr = torch.zeros((W, self.nv), device=dev)
        self._fq_xy = self.fq[:, None] + torch.arange(2, device=dev)       # (R, 2)
        self._fq_quat = self.fq[:, None] + torch.arange(3, 7, device=dev)  # (R, 4)
        self._grav_down = torch.tensor([0.0, 0.0, -1.0], device=dev)
        self._quat_id = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
        self._efc_arange = torch.arange(self.efc_type.shape[1], device=dev)
        self._cmd_buf = torch.zeros((W, R, 13), device=dev)
        self._kickoff_base = None
        self._needs_forward = False

    # ------------------------------------------------------------------ utils
    def rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def kickoff_positions(self, k):
        """(k, R, 3) kickoff formation + noise (team 1 mirrored through the centre)."""
        if self._kickoff_base is None:
            form = torch.as_tensor(F.kickoff_formation(self.cfg.n_per_team, self.cfg.pitch), dtype=torch.float32,
                                   device=self.device)
            self._kickoff_base = torch.cat(
                [form, torch.stack([-form[:, 0], -form[:, 1], form[:, 2] + math.pi], 1)], 0).unsqueeze(0)
        noise = torch.cat([self.randn(k, self.n, 2) * self.cfg.kickoff_noise, self.randn(k, self.n, 1) * 0.15], -1)
        return self._kickoff_base + noise

    def _full_targets(self, pol_targets):
        full = torch.empty(pol_targets.shape[:-1] + (self.J,), device=self.device)
        full[..., self.pol_cols] = pol_targets
        full[..., self.mouth_col] = self.mouth_target
        return full

    # ------------------------------------------------------------------ reset
    def flush_forward(self):
        """Run a deferred sim.forward() if a reset(..., forward=False) is pending."""
        if self._needs_forward:
            self.sim.forward()
            self._needs_forward = False

    def reset(self, env_ids, players=None, ball=None, ball_vel=None, forward=True):
        """Reset worlds env_ids (long tensor). players (k, R, 3) (x, y, yaw); ball (k, 2)."""
        k = len(env_ids)
        if k == 0:
            return
        dev = self.device
        if players is None:
            players = self.kickoff_positions(k)
        if ball is None:
            ball = torch.zeros((k, 2), device=dev)
        if ball_vel is None:
            ball_vel = torch.zeros((k, 2), device=dev)
        self.sim.reset(env_ids)
        q = self.qpos0.repeat(k, 1)
        fq = self.fq
        x, y, yaw = players[..., 0], players[..., 1], players[..., 2]
        rows = torch.arange(k, device=dev)[:, None]
        q[rows, fq] = x
        q[rows, fq + 1] = y
        q[rows, fq + 2] = 0.125
        q[rows, fq + 3] = torch.cos(yaw / 2)
        q[rows, fq + 4] = 0.0
        q[rows, fq + 5] = 0.0
        q[rows, fq + 6] = torch.sin(yaw / 2)
        q[:, self.pq.reshape(-1)] = self.default_pose.repeat(self.n)
        q[:, self.mouth_q] = self.mouth_target
        b = self.ball_q
        q[:, b:b + 2] = ball
        q[:, b + 2] = F.BALL_R
        q[:, b + 3:b + 7] = self._quat_id
        self.qpos[env_ids] = q
        v = torch.zeros((k, self.nv), device=dev)
        v[:, self.ball_v:self.ball_v + 2] = ball_vel
        self.qvel[env_ids] = v
        self.ctrl[env_ids] = 0.0
        lo, hi = self.cfg.vin_range
        self.bam.vin[env_ids] = lo + (hi - lo) * self.rand(k, self.n, 1)
        self.bam.prev_torque[env_ids] = 0.0
        tgt = self._full_targets(self.default_pose.expand(k, self.n, 14))
        self.bam.q_target[env_ids] = tgt
        self.command[env_ids] = tgt
        self.hist[env_ids] = tgt.unsqueeze(2).expand(-1, -1, self.max_lag + 1, -1)
        if forward:
            self.sim.forward()
            self._needs_forward = False
        else:
            self._needs_forward = True
        self.last_action[env_ids] = 0.0
        self.recovering[env_ids] = False
        self.getup_run[env_ids] = 0
        self.unstick_left[env_ids] = 0
        self.twist[env_ids] = 0.0
        self.prev_xy[env_ids] = players[..., :2]
        self.vel_est[env_ids] = 0.0
        if self.option_layer is not None:
            self.option_layer.reset(env_ids)

    # ------------------------------------------------------------- physics
    def _bam_update(self):
        if self._needs_forward:
            self.flush_forward()
        q = self.qpos[:, self.qidx]                      # (W, R, J)
        dq = self.qvel[:, self.didx]
        tau = self.bam.torque(self.bam.q_target, q, dq, self.cfg.vin_drop_gain, IP.BAM_VIN_MIN)
        self.ctrl[:, self.act_idx] = tau
        ext = -self.qfrc_bias[:, self.didx] + self.qfrc_constraint[:, self.didx]
        n_max = self.efc_type.shape[1]
        if self._efc_arange.shape[0] != n_max:
            self._efc_arange = torch.arange(n_max, device=self.device)
        valid = self._efc_arange[None] < self.nefc[:, None]
        is_fr = valid & (self.efc_type == _FRICTION_DOF)
        self._fr.zero_()
        self._fr.scatter_add_(1, torch.where(is_fr, self.efc_id, 0).long(),
                              torch.where(is_fr, self.efc_force, 0.0))
        ext = ext - self._fr[:, self.didx]
        fl, _ = self.bam.frictions(self.qfrc_actuator[:, self.didx], ext, dq)
        self.dof_frictionloss[:, self.didx] = fl

    def _delay_apply(self):
        self.hist = torch.roll(self.hist, -1, dims=2)
        self.hist[:, :, -1] = self.command
        lag = torch.randint(self.min_lag, self.max_lag + 1, (self.W, self.n), generator=self.gen, device=self.device)
        idx = (self.max_lag - lag)[..., None, None].expand(-1, -1, 1, self.J)
        self.bam.q_target = torch.gather(self.hist, 2, idx).squeeze(2)

    def _ll_obs(self):
        if self._needs_forward:
            self.flush_forward()
        quat = self.qpos[:, self._fq_quat]                               # (W, R, 4)
        w, xyz = quat[..., :1], quat[..., 1:]
        g = self._grav_down.expand_as(xyz)
        t = 2 * torch.cross(xyz, g, dim=-1)
        pg = g - w * t + torch.cross(xyz, t, dim=-1)
        self._cmd_buf[..., :3] = self.twist
        return torch.cat([self.sensordata[:, self.gyro], pg, self.qpos[:, self.pq] - self.default_pose,
                          self.qvel[:, self.pv], self.last_action, self._cmd_buf], -1)

    def board_guard(self, twist, guard_m, pos=None, c=None, s=None):
        """(W, R, 3) body-frame twist with the component INTO a board removed for robots within
        guard_m (trunk centre) of that board (WalkerSpec.board_guard_m)."""
        if pos is None:
            pos = self.qpos[:, self._fq_xy]
        if c is None or s is None:
            quat = self.qpos[:, self._fq_quat]
            w, x, y, z = quat.unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy = twist[..., 0], twist[..., 1]
        wx, wy = c * vx - s * vy, s * vx + c * vy
        p = self.cfg.pitch
        sx, sy = torch.sign(pos[..., 0]), torch.sign(pos[..., 1])       # the near board is at +-L2 / +-W2
        mouth = pos[..., 1].abs() < p.goal_w / 2                          # the end board has the goal mouth
        wx = torch.where((p.L2 - pos[..., 0].abs() < guard_m) & ~mouth & (wx * sx > 0), 0.0, wx)
        wy = torch.where((p.W2 - pos[..., 1].abs() < guard_m) & (wy * sy > 0), 0.0, wy)
        out = twist.clone()
        out[..., 0], out[..., 1] = c * wx + s * wy, -s * wx + c * wy
        return out

    def board_backoff_twist(self, speed):
        """(W, R, 3) body-frame twist that walks each robot straight away from its nearest board."""
        pos = self.qpos[:, self._fq_xy]
        quat = self.qpos[:, self._fq_quat]
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        p = self.cfg.pitch
        gx, gy = p.L2 - pos[..., 0].abs(), p.W2 - pos[..., 1].abs()
        zero = torch.zeros_like(gx)
        nx = torch.where(gx < gy, -torch.sign(pos[..., 0]), zero)      # inward normal of the nearest board
        ny = torch.where(gx < gy, zero, -torch.sign(pos[..., 1]))
        c, s = torch.cos(yaw), torch.sin(yaw)
        tw = torch.zeros(pos.shape[:-1] + (3,), device=self.device)
        tw[..., 0] = speed * (c * nx + s * ny)
        tw[..., 1] = (speed * (-s * nx + c * ny)).clamp(-0.15, 0.15)   # the walkers side-step weakly
        return tw

    def _unstick_update(self, obs, up, a, walker, spec, sel=None):
        """Get-up hysteresis with WalkerSpec.getup_max_s (see there). Updates self.recovering for the
        robots in `sel` (W, R) bool (None = all) and returns `a` with the back-off walker actions."""
        if sel is None:
            sel = torch.ones_like(self.recovering)
        cos_on, cos_off = math.cos(math.radians(spec.getup_on_deg)), math.cos(math.radians(spec.getup_off_deg))
        fallen = up < FALL_UP_Z
        cooling = self.unstick_left > 0
        rec = torch.where(self.recovering, up < cos_off, up < cos_on) & (~cooling | fallen)
        run = torch.where(rec, self.getup_run + 1, 0)
        timeout = rec & (run > int(round(spec.getup_max_s / 0.02))) & ~fallen
        rec = rec & ~timeout
        left = torch.where(timeout, int(round(spec.unstick_s / 0.02)), (self.unstick_left - 1).clamp(min=0))
        self.unsticks += (timeout & sel).float()
        self.unstick_left = torch.where(sel, left, self.unstick_left)
        self.getup_run = torch.where(sel, torch.where(rec, run, 0), self.getup_run)
        self.recovering = torch.where(sel, rec, self.recovering)
        if spec.backoff_speed > 0:
            bo = sel & (self.unstick_left > 0) & ~self.recovering
            idx = bo.nonzero(as_tuple=True)
            if idx[0].numel():
                ob = obs[idx]
                ob[:, 48:51] = self.board_backoff_twist(spec.backoff_speed)[idx]
                a = a.clone()
                a[idx] = walker(ob)
        return a

    def ll_step(self):
        if self._needs_forward:
            self.flush_forward()
        obs = self._ll_obs()
        if self.option_layer is not None:
            a = self.option_layer.act(self, obs)
        else:
            if self.walker.board_guard_m is not None:
                obs = obs.clone()
                obs[..., 48:51] = self.board_guard(obs[..., 48:51], self.walker.board_guard_m)
            a = self.ll(obs)
            if self.getup is not None:
                up = -obs[..., 5]                                    # cos(tilt) = -projected gravity z
                if self.walker.getup_max_s is None:
                    self.recovering = torch.where(self.recovering, up < self._cos_off, up < self._cos_on)
                else:
                    a = self._unstick_update(obs, up, a, self.ll, self.walker)
                if self.recovering.any():
                    og = obs.clone()
                    og[..., walkers.CMD_SLICE] = 0.0
                    a = torch.where(self.recovering[..., None], self.getup(og), a)
                    self.recover_steps += self.recovering.float()
        self.last_action = a
        tgt = self._full_targets(self.default_pose + a)
        if self.cfg.command_delay:
            self.command = tgt
        else:
            self.bam.q_target = tgt
        for _ in range(4):
            if self.cfg.command_delay:
                self._delay_apply()
            self._bam_update()
            self.sim.step()

    def ball_xy(self):
        return self.qpos[:, self.ball_q:self.ball_q + 2]

    def hl_step(self, twists, n_ll=F.LL_PER_HL, callback=None):
        """twists (W, R, 3). Returns goal (W,) int: +1 team 0 scored, -1 team 1, 0 none.
        The first goal of the period counts (the CPU version stops the period there;
        here the world keeps simulating until the caller resets it)."""
        self.twist = twists.float()
        goal = torch.zeros(self.W, dtype=torch.long, device=self.device)
        for _ in range(n_ll):
            self.ll_step()
            if callback is not None:
                callback(self)
            b = self.ball_xy()
            g = goal_scored_t(b[:, 0], b[:, 1], self.cfg.pitch)
            goal = torch.where(goal == 0, g, goal)
        xy = self.qpos[:, self._fq_xy]
        self.vel_est = (xy - self.prev_xy) / (0.02 * n_ll)
        self.prev_xy = xy.clone()
        return goal

    # ------------------------------------------------------------------ state
    def state(self):
        quat = self.qpos[:, self._fq_quat]
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        up = 1 - 2 * (x * x + y * y)
        pos = self.qpos[:, self._fq_xy]
        return dict(pos=pos.clone(), yaw=yaw, vel=self.vel_est.clone(), fallen=up < FALL_UP_Z,
                    ball_pos=self.ball_xy().clone(),
                    ball_vel=self.qvel[:, self.ball_v:self.ball_v + 2].clone())

    def trunk_z(self):
        return self.qpos[:, self.fq + 2]


def goal_scored_t(bx, by, pitch=F.DEFAULT_PITCH):
    inside = torch.abs(by) < pitch.goal_w / 2
    pos = inside & (bx > pitch.L2 + F.BALL_R)
    neg = inside & (bx < -pitch.L2 - F.BALL_R)
    return pos.long() - neg.long()
