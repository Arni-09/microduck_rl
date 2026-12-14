#!/usr/bin/env python3
"""Where and why robots fall in the GPU football game (card t_946e6f8b).

Runs gpu_play.play() with a 50 Hz recorder hooked into every low-level step and writes, per FALL
(trunk tilt crossing 60 deg, the game's fall definition, here at 50 Hz):
  - the option phase (walk / dribble / lineup / settle / kick / recover) and whether the get-up
    policy was running, at the ONSET = the robot's last upright moment (tilt < 20 deg, not in get-up);
  - the HL twist and the measured trunk velocity (body frame) at the onset;
  - time since the last robot-robot, robot-ball and robot-board contact (any geom pair in the
    mjwarp contact pool with dist < 1 mm), distance to the nearest robot and the nearest board;
  - the fall direction relative to the heading (forward / back / left / right);
and per ROBOT-ROBOT CONTACT BOUT (consecutive 50 Hz steps in contact): duration and the trunk's
horizontal velocity change over the bout, v(step after the bout) - v(step before it) = the
"push" the walker felt, in the same unit as the training push DR (push_by_setting_velocity, m/s).
As a no-contact reference, the same velocity change over random 0.1 s windows without contact.

  uv run scripts/football/game/fall_diag.py --blue hier-dribble --red scripted --walker avgvx-guard \
      --matches 256 --seed 7000 --out football/eval/falls/hierdribble_vs_scripted_s7000.json
  uv run scripts/football/game/fall_diag.py --analyze football/eval/falls/*.json
"""
import argparse
import glob
import json
import math
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_play  # noqa: E402

from mjlab_microduck.football.physics import FALL_UP_Z  # noqa: E402

DT = 0.02
UPRIGHT_COS = math.cos(math.radians(20.0))      # onset = last step with tilt < 20 deg (and not in get-up)
CONTACT_DIST = 1e-3
PHASES = ("walk", "dribble", "lineup", "settle", "kick", "recover")
PARTS = ("feet", "legs", "trunk", "head")


class FallRecorder:
    """ll_callback for gpu_play.play(): per-robot contact/upright bookkeeping, fall + bout records."""

    def __init__(self, ph):
        self.ph = ph
        dev = self.dev = ph.device
        W, R = self.W, self.R = ph.W, ph.n
        m = ph.cpu.model
        # geom -> tag: robot index 0..R-1, R = ball, R+1 = board, R+2 = other (floor)
        root_of_robot = {}
        ball_root = None
        for j in range(m.njnt):
            if m.jnt_type[j] == 0:   # free joint
                adr = int(m.jnt_qposadr[j])
                b = int(m.body_rootid[m.jnt_bodyid[j]])
                if adr == ph.ball_q:
                    ball_root = b
                for i, fq in enumerate(ph.fq.tolist()):
                    if adr == fq:
                        root_of_robot[b] = i
        tag = np.full(m.ngeom, R + 2, dtype=np.int64)
        for g in range(m.ngeom):
            rb = int(m.body_rootid[m.geom_bodyid[g]])
            name = m.geom(g).name or ""
            if rb in root_of_robot:
                tag[g] = root_of_robot[rb]
            elif rb == ball_root:
                tag[g] = R
            elif name.startswith(("wall_", "goal_back", "goal_side")):
                tag[g] = R + 1
        self.tag = torch.as_tensor(tag, device=dev)
        # robot geom -> body part (PARTS): where robot-robot contacts touch
        part = np.zeros(m.ngeom, dtype=np.int64)
        for g in range(m.ngeom):
            bn = m.body(int(m.geom_bodyid[g])).name.split("_", 1)[-1]
            part[g] = (0 if bn.startswith("ankle") else 1 if bn.startswith(("leg", "hip", "knee", "foot"))
                       else 2 if bn.startswith("trunk") else 3)
        self.part = torch.as_tensor(part, device=dev)
        # free-joint dof address per robot (trunk linear velocity = qvel[dof:dof+3], world frame)
        fdof = []
        for fq in ph.fq.tolist():
            j = [j for j in range(m.njnt) if m.jnt_type[j] == 0 and m.jnt_qposadr[j] == fq][0]
            fdof.append(int(m.jnt_dofadr[j]))
        self.fdof = torch.as_tensor(fdof, device=dev)
        wd = ph.sim.wp_data
        import warp as wp
        self.c_geom = wp.to_torch(wd.contact.geom)
        self.c_world = wp.to_torch(wd.contact.worldid)
        self.c_dist = wp.to_torch(wd.contact.dist)
        self.nacon = wp.to_torch(wd.nacon)
        self.c_frame = wp.to_torch(wd.contact.frame)
        # robot mass (root subtree) -> contact impulse / mass = the velocity change the push gave
        self.mass = float(m.body_subtreemass[[b for b, i in root_of_robot.items() if i == 0][0]])
        # 200 Hz hook: integrate the horizontal contact impulse other robots apply to each robot
        import mujoco_warp as mjw
        self._mjw, self._wp = mjw, wp
        nmax = self.c_geom.shape[0]
        self._ids = wp.array(np.arange(nmax, dtype=np.int32), dtype=int, device=str(dev))
        self._fbuf = wp.zeros(nmax, dtype=wp.spatial_vector, device=str(dev))
        self._fbuf_t = wp.to_torch(self._fbuf)
        self.imp_acc = torch.zeros(W, R, 2, device=dev)       # impulse over the current LL step (N s)
        self.rr_acc = torch.zeros(W, R, dtype=torch.bool, device=dev)
        self.fpeak_acc = torch.zeros(W, R, device=dev)
        self.parts_acc = torch.zeros(W, R, 2, len(PARTS), dtype=torch.bool, device=dev)   # [own, partner] parts
        orig_step = ph.sim.step

        def step_with_hook():
            orig_step()
            self._physics_hook()
        ph.sim.step = step_with_hook
        z = lambda: torch.zeros(W, R, device=dev)
        self.bout_imp = torch.zeros(W, R, 2, device=dev)
        self.bout_fpeak = z()
        self.t = 0
        self.last_rr, self.last_rb, self.last_board = z() - 1e9, z() - 1e9, z() - 1e9
        self.ok_t = z()
        self.ok_phase = torch.zeros(W, R, dtype=torch.long, device=dev)
        self.ok_twist = torch.zeros(W, R, 3, device=dev)
        self.ok_vel = torch.zeros(W, R, 2, device=dev)
        self.last_fall_t = z() - 1e9
        self.was_fallen = torch.zeros(W, R, dtype=torch.bool, device=dev)
        self.in_bout = torch.zeros(W, R, dtype=torch.bool, device=dev)
        self.bout_t0 = z()
        self.bout_v0 = torch.zeros(W, R, 2, device=dev)
        self.bout_partner = torch.zeros(W, R, dtype=torch.long, device=dev)
        self.v_prev = torch.zeros(W, R, 2, device=dev)
        self.pos_prev = None
        self.ref_v0 = None
        self.falls, self.bouts, self.ref_dv = [], [], []

    # ------------------------------------------------------------------
    def _physics_hook(self):
        """After every physics step (200 Hz): horizontal impulse from robot-robot contacts, no host sync."""
        W, R = self.W, self.R
        self._fbuf_t.zero_()
        self._mjw.contact_force(self.ph.sim.wp_model, self.ph.sim.wp_data, self._ids, True, self._fbuf)
        nmax = self.c_geom.shape[0]
        valid = torch.arange(nmax, device=self.dev) < self.nacon[0]
        g = self.c_geom.long().clamp(min=0)
        t0, t1 = self.tag[g[:, 0]], self.tag[g[:, 1]]
        m = valid & (t0 < R) & (t1 < R) & (t0 != t1) & (self.c_dist < CONTACT_DIST)
        f = self._fbuf_t[:, :2] * m[:, None].float()                       # world xy force (contact frame -> world)
        w = self.c_world.long().clamp(min=0, max=W - 1)
        flat = self.imp_acc.view(-1, 2)
        dt = 0.005
        # equal and opposite: +f on one geom's robot, -f on the other's (the global sign convention
        # cancels in |impulse|, the two robots always get opposite signs)
        flat.index_add_(0, w * R + t1.clamp(max=R - 1), f * dt)
        flat.index_add_(0, w * R + t0.clamp(max=R - 1), -f * dt)
        hit = torch.zeros(W * R, device=self.dev)
        hit.index_add_(0, w * R + t1.clamp(max=R - 1), m.float())
        hit.index_add_(0, w * R + t0.clamp(max=R - 1), m.float())
        self.rr_acc |= hit.view(W, R) > 0
        fn = torch.zeros(W * R, device=self.dev)
        fn.index_add_(0, w * R + t1.clamp(max=R - 1), torch.linalg.norm(f, dim=-1))
        fn.index_add_(0, w * R + t0.clamp(max=R - 1), torch.linalg.norm(f, dim=-1))
        self.fpeak_acc = torch.maximum(self.fpeak_acc, fn.view(W, R))
        # body parts in contact: own part of each side's robot, and the partner's
        p0, p1 = self.part[g[:, 0]], self.part[g[:, 1]]
        P = len(PARTS)
        pa = torch.zeros(W * R * 2 * P, device=self.dev)
        r0, r1 = t0.clamp(max=R - 1), t1.clamp(max=R - 1)
        pa.index_add_(0, ((w * R + r0) * 2 + 0) * P + p0, m.float())
        pa.index_add_(0, ((w * R + r0) * 2 + 1) * P + p1, m.float())
        pa.index_add_(0, ((w * R + r1) * 2 + 0) * P + p1, m.float())
        pa.index_add_(0, ((w * R + r1) * 2 + 1) * P + p0, m.float())
        self.parts_acc |= pa.view(W, R, 2, P) > 0

    def _contacts(self):
        W, R = self.W, self.R
        n = int(self.nacon[0])
        rr = torch.zeros(W, R, dtype=torch.bool, device=self.dev)
        partner = torch.full((W, R), -1, dtype=torch.long, device=self.dev)
        rb = torch.zeros_like(rr)
        bd = torch.zeros_like(rr)
        if n == 0:
            return rr, partner, rb, bd
        g = self.c_geom[:n].long()
        w = self.c_world[:n].long()
        ok = self.c_dist[:n] < CONTACT_DIST
        t0, t1 = self.tag[g[:, 0]], self.tag[g[:, 1]]
        for a, b in ((t0, t1), (t1, t0)):
            isr = ok & (a < R)
            ar = a.clamp(max=R - 1)
            m_rr = isr & (b < R) & (b != a)
            rr[w[m_rr], ar[m_rr]] = True
            partner[w[m_rr], ar[m_rr]] = b[m_rr]
            m_rb = isr & (b == R)
            rb[w[m_rb], ar[m_rb]] = True
            m_bd = isr & (b == R + 1)
            bd[w[m_bd], ar[m_bd]] = True
        return rr, partner, rb, bd

    def __call__(self, ph):
        self.t += 1
        now = self.t * DT
        W, R, dev = self.W, self.R, self.dev
        q = ph.qpos
        pos = q[:, ph.fq[:, None] + torch.arange(2, device=dev)]
        quat = q[:, ph.fq[:, None] + torch.arange(3, 7, device=dev)]
        qw, qx, qy, qz = quat.unbind(-1)
        up = 1 - 2 * (qx * qx + qy * qy)
        yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        v = ph.qvel[:, self.fdof[:, None] + torch.arange(2, device=dev)]          # world xy
        # teleports (kickoff after a goal / world reset): forget bouts and onsets in those worlds
        tele = torch.zeros(W, dtype=torch.bool, device=dev)
        if self.pos_prev is not None:
            tele = (torch.linalg.norm(pos - self.pos_prev, dim=-1) > 0.1).any(1)
        self.pos_prev = pos.clone()
        rr, partner, rb, bd = self._contacts()
        rr = rr | self.rr_acc                      # any robot-robot contact in the last 4 physics steps
        self.last_rr = torch.where(rr, now, self.last_rr)
        self.last_rb = torch.where(rb, now, self.last_rb)
        self.last_board = torch.where(bd, now, self.last_board)

        layer = ph.option_layer
        phase = layer.phase if layer is not None else torch.zeros(W, R, dtype=torch.long, device=dev)
        rec = ph.recovering
        okm = (up > UPRIGHT_COS) & ~rec
        self.ok_t = torch.where(okm, now, self.ok_t)
        self.ok_phase = torch.where(okm, phase, self.ok_phase)
        self.ok_twist = torch.where(okm[..., None], ph.twist, self.ok_twist)
        c, s = torch.cos(yaw), torch.sin(yaw)
        vb = torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)
        self.ok_vel = torch.where(okm[..., None], vb, self.ok_vel)

        # ---- falls
        fallen = up < FALL_UP_Z
        newf = fallen & ~self.was_fallen & ~tele[:, None]
        self.was_fallen = fallen
        if bool(newf.any()):
            wi, ri = torch.nonzero(newf, as_tuple=True)
            d = torch.linalg.norm(pos[wi][:, :, None] - pos[wi][:, None], dim=-1)    # (k,R,R)
            dn = d[torch.arange(len(wi), device=dev), ri]
            dn[torch.arange(len(wi), device=dev), ri] = 1e9
            nearest = dn.min(-1).values
            p = ph.cfg.pitch
            pr = pos[wi, ri]
            board = torch.minimum(p.L2 - pr[:, 0].abs(), p.W2 - pr[:, 1].abs())
            # lean direction: trunk up axis (world) xy, relative to the heading
            ux = 2 * (qx * qz + qw * qy)
            uy = 2 * (qy * qz - qw * qx)
            lean = torch.atan2(uy, ux)[wi, ri] - yaw[wi, ri]
            rows = dict(world=wi, robot=ri, onset_t=self.ok_t[wi, ri], prev_fall_t=self.last_fall_t[wi, ri],
                        phase=self.ok_phase[wi, ri], in_getup=rec[wi, ri],
                        twist=self.ok_twist[wi, ri], vel=self.ok_vel[wi, ri],
                        last_rr=self.last_rr[wi, ri], last_rb=self.last_rb[wi, ri],
                        last_board=self.last_board[wi, ri], nearest=nearest, board=board,
                        lean=torch.remainder(lean + math.pi, 2 * math.pi) - math.pi)
            rows = {k: v_.cpu().numpy() for k, v_ in rows.items()}
            for k in range(len(wi)):
                self.falls.append(dict(
                    t=round(now, 2), world=int(rows["world"][k]), robot=int(rows["robot"][k]),
                    onset_t=round(float(rows["onset_t"][k]), 2),
                    refall=bool(rows["onset_t"][k] < rows["prev_fall_t"][k]),
                    phase=PHASES[int(rows["phase"][k])], getup_at_fall=bool(rows["in_getup"][k]),
                    twist=[round(float(x), 3) for x in rows["twist"][k]],
                    vel_body=[round(float(x), 3) for x in rows["vel"][k]],
                    dt_rr=round(now - float(rows["last_rr"][k]), 2), dt_ball=round(now - float(rows["last_rb"][k]), 2),
                    dt_board=round(now - float(rows["last_board"][k]), 2),
                    nearest_robot_m=round(float(rows["nearest"][k]), 3), board_m=round(float(rows["board"][k]), 3),
                    lean_deg=round(math.degrees(float(rows["lean"][k])), 1)))
            self.last_fall_t = torch.where(newf, now, self.last_fall_t)

        # ---- robot-robot contact bouts: contact impulse (200 Hz, /mass = velocity change) and the
        #      trunk velocity change over the bout (includes the robot's own gait accelerations)
        imp_step, fpk = self.imp_acc.clone(), self.fpeak_acc.clone()
        pst = self.parts_acc.clone()
        self.imp_acc.zero_()
        self.rr_acc.zero_()
        self.fpeak_acc.zero_()
        self.parts_acc.zero_()
        start = rr & ~self.in_bout
        self.bout_t0 = torch.where(start, now, self.bout_t0)
        self.bout_v0 = torch.where(start[..., None], self.v_prev, self.bout_v0)
        self.bout_imp = torch.where(start[..., None], 0.0, self.bout_imp) + imp_step
        self.bout_fpeak = torch.where(start, fpk, torch.maximum(self.bout_fpeak, fpk))
        if not hasattr(self, "bout_parts"):
            self.bout_parts = torch.zeros_like(pst)
        self.bout_parts = torch.where(start[..., None, None], pst, self.bout_parts | pst)
        self.bout_partner = torch.where(rr & (partner >= 0), partner, self.bout_partner)
        end = self.in_bout & ~rr
        valid_end = end & ~tele[:, None]
        if bool(valid_end.any()):
            wi, ri = torch.nonzero(valid_end, as_tuple=True)
            dv = (v[wi, ri] - self.bout_v0[wi, ri]).cpu().numpy()
            dvi = (self.bout_imp[wi, ri] / self.mass).cpu().numpy()
            fp = self.bout_fpeak[wi, ri].cpu().numpy()
            bp = self.bout_parts[wi, ri].cpu().numpy()
            t0 = self.bout_t0[wi, ri].cpu().numpy()
            pa = self.bout_partner[wi, ri].cpu().numpy()
            upn = up[wi, ri].cpu().numpy()
            for k in range(len(wi)):
                self.bouts.append(dict(world=int(wi[k]), robot=int(ri[k]), partner=int(pa[k]), t0=round(float(t0[k]), 2),
                                       dur=round(now - DT - float(t0[k]), 2), dv=[round(float(x), 3) for x in dv[k]],
                                       dv_imp=[round(float(x), 4) for x in dvi[k]], fpeak=round(float(fp[k]), 2),
                                       own_parts=[PARTS[i] for i in range(len(PARTS)) if bp[k, 0, i]],
                                       partner_parts=[PARTS[i] for i in range(len(PARTS)) if bp[k, 1, i]],
                                       up_end=round(float(upn[k]), 3)))
        self.in_bout = torch.where(tele[:, None], False, rr)
        # ---- no-contact reference: |v(t+0.1 s) - v(t)| on robots out of contact, upright, every 1 s
        if self.t % 50 == 0:
            self.ref_v0 = (v.clone(), (now - self.last_rr > 1.0) & (up > UPRIGHT_COS))
        elif self.ref_v0 is not None and self.t % 50 == 5:
            v0, m0 = self.ref_v0
            m0 = m0 & (now - self.last_rr > 1.0) & ~tele[:, None]
            dv = torch.linalg.norm(v - v0, dim=-1)[m0]
            self.ref_dv.extend(dv.cpu().numpy().round(3).tolist())
            self.ref_v0 = None
        self.v_prev = v.clone()


# ---------------------------------------------------------------------- analysis
def classify(f):
    """One cause per fall, first match wins (order = how directly the cause explains it)."""
    if f["refall"]:
        return "get-up re-fall"
    if f["phase"] in ("kick", "settle", "recover"):
        return "kick skill"
    win = f["t"] - f["onset_t"] + 0.5           # contact within 0.5 s before the onset .. the fall
    if f["dt_rr"] <= win:
        return "robot contact"
    if f["dt_board"] <= win or f["board_m"] < 0.08:
        return "board"
    if f["dt_ball"] <= win:
        return "ball contact"
    return "no contact (walker itself)"


def analyze(paths):
    for p in paths:
        J = json.load(open(p))
        s, falls, bouts, ref = J["summary"], J["falls"], J["bouts"], J["ref_dv"]
        M = s["matches"]
        nteam = 2 * M
        print(f"\n## {os.path.basename(p)}  ({J['args']['blue']} vs {J['args']['red']}, walker {J['args']['walker']},"
              f" {M} matches x {s['duration']:.0f} s, seed {J['args']['seed']})")
        print(f"game falls/team-match blue {s['blue_falls_per_match']:.2f} red {s['red_falls_per_match']:.2f};"
              f" recorder (50 Hz): {len(falls) / nteam:.2f} per team-match ({len(falls)} falls)")
        cats = {}
        for f in falls:
            cats.setdefault(classify(f), []).append(f)
        print("| cause | falls | share | per team-match | phase at onset (walk/dribble/lineup) |")
        print("|---|---|---|---|---|")
        for k in ("robot contact", "no contact (walker itself)", "board", "ball contact", "kick skill", "get-up re-fall"):
            L = cats.get(k, [])
            ph = {x: sum(f["phase"] == x for f in L) for x in ("walk", "dribble", "lineup")}
            print(f"| {k} | {len(L)} | {len(L) / max(len(falls), 1):.0%} | {len(L) / nteam:.3f} |"
                  f" {ph['walk']}/{ph['dribble']}/{ph['lineup']} |")
        # walker-alone falls: commands and speeds
        A = cats.get("no contact (walker itself)", [])
        if A:
            tw = np.array([f["twist"] for f in A])
            vel = np.array([f["vel_body"] for f in A])
            lean = np.array([f["lean_deg"] for f in A])
            dirs = {"forward": np.mean(np.abs(lean) < 45), "back": np.mean(np.abs(lean) > 135),
                    "left": np.mean((lean > 45) & (lean < 135)), "right": np.mean((lean < -45) & (lean > -135))}
            print(f"walker-alone: HL twist at onset mean vx {tw[:, 0].mean():+.2f} |wz| {np.abs(tw[:, 2]).mean():.2f};"
                  f" turning (|wz|>=0.4) {np.mean(np.abs(tw[:, 2]) >= 0.4):.0%}, fwd+turn {np.mean((tw[:, 0] > 0.2) & (np.abs(tw[:, 2]) >= 0.4)):.0%},"
                  f" stand {np.mean(np.abs(tw).sum(1) < 1e-6):.0%}; trunk vx {vel[:, 0].mean():+.2f};"
                  f" onset->fall {np.median([f['t'] - f['onset_t'] for f in A]):.2f} s median;"
                  f" lean " + ", ".join(f"{k} {v:.0%}" for k, v in dirs.items()))
        C = cats.get("robot contact", [])
        if C:
            print(f"robot-contact falls: median nearest robot at the fall {np.median([f['nearest_robot_m'] for f in C]):.2f} m;"
                  f" phase dribble {np.mean([f['phase'] == 'dribble' for f in C]):.0%}")
        if bouts:
            # base rate: share of robot-time that a random moment would be labelled "robot contact"
            # (a contact within the last 0.7 s = 0.5 s window + the median onset->fall time)
            iv = {}
            for b in bouts:
                iv.setdefault((b["world"], b["robot"]), []).append((b["t0"], b["t0"] + b["dur"] + 0.7))
            cov = 0.0
            for L_ in iv.values():
                L_.sort()
                cs, ce = L_[0]
                for a_, e_ in L_[1:]:
                    if a_ > ce:
                        cov += ce - cs
                        cs, ce = a_, e_
                    else:
                        ce = max(ce, e_)
                cov += ce - cs
            share = cov / (M * 2 * J["robots_per_team"] * s["duration"])
            pc = len(C) / max(len(falls), 1)
            print(f"base rate: {share:.0%} of robot-time is within 0.7 s after a robot contact -> contact falls"
                  f" {pc:.0%} = {pc / max(share, 1e-9):.1f}x the base rate")
        # contact bouts: push size and fall probability
        if bouts:
            dv = np.array([np.hypot(*b["dv"]) for b in bouts])
            fall_after = []
            fidx = {}
            for f in falls:
                fidx.setdefault((f["world"], f["robot"]), []).append(f["t"])
            for b in bouts:
                ts = fidx.get((b["world"], b["robot"]), [])
                fall_after.append(any(b["t0"] <= t <= b["t0"] + b["dur"] + 1.5 for t in ts))
            fall_after = np.array(fall_after)
            q = np.percentile(dv, [50, 90, 99])
            rq = np.percentile(ref, [50, 90, 99]) if ref else [float("nan")] * 3
            print(f"robot-robot contact bouts: {len(bouts) / (nteam * J['robots_per_team']):.1f} per robot-match, duration median"
                  f" {np.median([b['dur'] for b in bouts]):.2f} s; trunk |dv| p50/p90/p99 {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f} m/s"
                  f" (no-contact 0.1 s reference {rq[0]:.2f}/{rq[1]:.2f}/{rq[2]:.2f})")
            if "dv_imp" in bouts[0]:
                di = np.array([np.hypot(*b["dv_imp"]) for b in bouts])
                fp = np.array([b["fpeak"] for b in bouts])
                qi = np.percentile(di, [50, 90, 99, 99.9])
                print(f"contact impulse / robot mass (= push dv): p50/p90/p99/p99.9 {qi[0]:.3f}/{qi[1]:.3f}/{qi[2]:.3f}/{qi[3]:.3f}"
                      f" m/s; max {di.max():.2f}; peak horizontal force p50/p99 {np.percentile(fp, 50):.1f}/{np.percentile(fp, 99):.1f} N")
                print("| impulse/mass m/s | bouts | share | fell within 1.5 s |")
                print("|---|---|---|---|")
                for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 9)):
                    m = (di >= lo) & (di < hi)
                    print(f"| {lo:.2f}-{hi if hi < 9 else 'inf'} | {m.sum()} | {m.mean():.1%} |"
                          f" {fall_after[m].mean() if m.any() else float('nan'):.1%} |")
            if "own_parts" in bouts[0]:
                print("| own part touched (any in bout) | bouts | fell within 1.5 s | partner part (any) | bouts | fell |")
                print("|---|---|---|---|---|---|")
                for pn in PARTS:
                    mo = np.array([pn in b["own_parts"] for b in bouts])
                    mp = np.array([pn in b["partner_parts"] for b in bouts])
                    print(f"| {pn} | {mo.sum()} | {fall_after[mo].mean() if mo.any() else float('nan'):.1%} |"
                          f" {pn} | {mp.sum()} | {fall_after[mp].mean() if mp.any() else float('nan'):.1%} |")
            print("| bout trunk abs(dv) m/s | bouts | fell within 1.5 s |")
            print("|---|---|---|")
            for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 9)):
                m = (dv >= lo) & (dv < hi)
                print(f"| {lo:.1f}-{hi if hi < 9 else 'inf'} | {m.sum()} | {fall_after[m].mean() if m.any() else float('nan'):.1%} |")
            durs = np.array([b["dur"] for b in bouts])
            print("| bout duration s | bouts | fell within 1.5 s |")
            print("|---|---|---|")
            for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 2), (2, 1e9)):
                m = (durs >= lo) & (durs < hi)
                print(f"| {lo}-{hi if hi < 1e9 else 'inf'} | {m.sum()} | {fall_after[m].mean() if m.any() else float('nan'):.1%} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", nargs="*", default=None)
    ap.add_argument("--blue")
    ap.add_argument("--red")
    ap.add_argument("--matches", type=int, default=256)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--out")
    gpu_play.add_game_args(ap)
    ap.add_argument("--blue-walker", default=None)
    ap.add_argument("--red-walker", default=None)
    a = ap.parse_args()
    if a.analyze is not None:
        paths = [p for g in a.analyze for p in sorted(glob.glob(g))]
        analyze(paths)
        return
    kw = gpu_play.game_kw(a)
    env = gpu_play.make_env(a.matches, a.duration, a.seed, "cuda:0", **kw)
    rec = FallRecorder(env.phys)
    t0 = time.time()
    s, per = gpu_play.play(a.blue, a.red, a.matches, a.duration, a.seed, env=env, blue_walker=a.blue_walker,
                           red_walker=a.red_walker, ll_callback=rec, **kw)
    s["wall_s"] = time.time() - t0
    print(gpu_play.fmt(f"{a.blue} vs {a.red}", s), f"| {s['wall_s']:.0f} s", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(summary=s, args=vars(a), falls=rec.falls, bouts=rec.bouts, ref_dv=rec.ref_dv,
                   robots_per_team=env.npt), open(a.out, "w"))
    analyze([a.out])


if __name__ == "__main__":
    main()
