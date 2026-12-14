#!/usr/bin/env python3
"""Where would a kick start in the game? Record robot + ball states at every HL decision point (0.2 s)
at which a robot is near the ball, from GPU football matches (card t_91337096, forgiving kick).

A learned selector can call KICK at any decision point, so the kick-start distribution is the set
of (robot, ball) states at decision points where the ball is within reach. Recorded for every
upright robot not in the get-up whose ball sits in a box in front of it (robot yaw frame,
x in [-0.05, 0.45] m, |y| < 0.30 m: wider than any sensible reach, so the report shows the tails):

    states   (n, 39)  mdp.robot_state_for_bank layout (15 joints in layout order, mouth incl.):
                      joint pos, joint vel, z, roll, pitch, lin vel (yaw frame), ang vel (body)
    ball_rel (n, 2)   ball position in the robot yaw frame (m, from the trunk root)
    ball_vel (n, 2)   ball velocity in the robot yaw frame (m/s)
    aim_goal (n,)     direction ball -> opponent goal centre minus robot yaw (rad, + = left)
    phase    (n,)     the robot's option phase (options.PHASE_NAMES; walk-only teams = 0)
    team_hier (n,)    True for robots of the hierarchical (option-using) side

  uv run scripts/football/game/record_kick_starts.py --blue hier-dribble --red scripted \
      --walker avgvx-guard --matches 128 --duration 60 --out football/eval/kick_starts/hierdribble_vs_scripted.pt
"""
import argparse
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_play  # noqa: E402

from mjlab_microduck import layout  # noqa: E402
from mjlab_microduck.football.physics import FALL_UP_Z  # noqa: E402

BOX_X, BOX_Y = (-0.05, 0.45), 0.30


def quat_rpy(q):
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class Recorder:
    def __init__(self, every=10):
        self.every, self.k, self.rows = every, 0, []
        self.blue_is = None

    def __call__(self, ph):
        self.k += 1
        if self.k % self.every:
            return
        dev = ph.device
        cpu = ph.cpu
        if not hasattr(self, "fv"):
            names0 = [n.removeprefix("p0_") for n in cpu._robot_acts[0]]
            assert tuple(names0) == layout.JOINT_NAMES, names0
            self.fv = torch.as_tensor([ix["fv"] for ix in cpu.idx], device=dev)
        fq, fv = ph.fq, self.fv
        q = ph.qpos[:, fq[:, None] + torch.arange(7, device=dev)]          # (W, R, 7)
        v = ph.qvel[:, fv[:, None] + torch.arange(6, device=dev)]          # (W, R, 6)
        roll, pitch, yaw = quat_rpy(q[..., 3:7])
        c, s = torch.cos(yaw), torch.sin(yaw)
        b = ph.ball_xy()[:, None]
        bv = ph.qvel[:, ph.ball_v:ph.ball_v + 2][:, None]
        rel = b - q[..., :2]
        bx, by = c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]
        bvx, bvy = c * bv[..., 0] + s * bv[..., 1], -s * bv[..., 0] + c * bv[..., 1]
        up = 1 - 2 * (q[..., 4] ** 2 + q[..., 5] ** 2)
        near = (bx > BOX_X[0]) & (bx < BOX_X[1]) & (by.abs() < BOX_Y) & (up > FALL_UP_Z) & ~ph.recovering
        if not near.any():
            return
        W, R = near.shape
        team = (torch.arange(R, device=dev) // (R // 2))[None].expand(W, R)
        goal_x = torch.where(team == 0, ph.cfg.pitch.L2, -ph.cfg.pitch.L2)
        aim = torch.atan2(-b[..., 1].expand(W, R), goal_x - b[..., 0])
        aim = torch.remainder(aim - yaw + math.pi, 2 * math.pi) - math.pi
        vy_ = torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)
        st = torch.cat([ph.qpos[:, ph.qidx], ph.qvel[:, ph.didx], q[..., 2:3], roll[..., None], pitch[..., None],
                        vy_, v[..., 3:6]], -1)                              # (W, R, 39)
        lay = ph.option_layer
        phase = lay.phase if lay is not None else torch.zeros(W, R, dtype=torch.long, device=dev)
        hier = self.blue_is if self.blue_is is not None else torch.zeros(W, R, dtype=torch.bool, device=dev)
        m = near
        self.rows.append(dict(states=st[m].cpu(), ball_rel=torch.stack([bx, by], -1)[m].cpu(),
                              ball_vel=torch.stack([bvx, bvy], -1)[m].cpu(), aim_goal=aim[m].cpu(),
                              phase=phase[m].cpu(), team_hier=hier[m].cpu()))

    def result(self):
        return {k: torch.cat([r[k] for r in self.rows]) for k in self.rows[0]}


def pct(x, qs=(5, 25, 50, 75, 95)):
    return " ".join(f"p{q} {np.percentile(x, q):+.3f}" for q in qs)


def report(d, mask, tag):
    br, bv, st = d["ball_rel"][mask].numpy(), d["ball_vel"][mask].numpy(), d["states"][mask].numpy()
    aim = np.degrees(d["aim_goal"][mask].numpy())
    n = len(br)
    spd = np.linalg.norm(bv, axis=1)
    rspd = np.linalg.norm(st[:, 33:35], axis=1)
    print(f"\n== {tag}: n = {n}")
    if n == 0:
        return
    print(f"  ball x (fwd, m)        {pct(br[:, 0])}")
    print(f"  ball y (left, m)       {pct(br[:, 1])}")
    print(f"  ball speed (m/s)       {pct(spd)}  share > 0.1: {np.mean(spd > 0.1):.2f}, > 0.3: {np.mean(spd > 0.3):.2f}")
    print(f"  ball vx / vy (m/s)     {pct(bv[:, 0])}\n                         {pct(bv[:, 1])}")
    print(f"  robot speed (m/s)      {pct(rspd)}   yaw rate {pct(st[:, 38])}")
    print(f"  aim to goal (deg)      {pct(aim)}   |aim| < 15: {np.mean(np.abs(aim) < 15):.2f}, < 30: "
          f"{np.mean(np.abs(aim) < 30):.2f}, < 60: {np.mean(np.abs(aim) < 60):.2f}")
    print(f"  tilt (deg)             {pct(np.degrees(np.hypot(st[:, 31], st[:, 32])))}")
    # 2D occupancy of the ball offset (share per cell, rows x, cols y)
    xe, ye = np.arange(-0.05, 0.451, 0.05), np.arange(-0.30, 0.301, 0.10)
    h, _, _ = np.histogram2d(br[:, 0], br[:, 1], bins=[xe, ye])
    print("  ball offset occupancy (% of n): rows x [m], cols y " + " ".join(f"{a:+.1f}..{b:+.1f}" for a, b in zip(ye[:-1], ye[1:])))
    for i in range(len(xe) - 1):
        print(f"    x {xe[i]:+.2f}..{xe[i + 1]:+.2f}  " + " ".join(f"{100 * h[i, j] / n:9.1f}" for j in range(len(ye) - 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", default="hier-dribble")
    ap.add_argument("--red", default="scripted")
    ap.add_argument("--matches", type=int, default=128)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=9100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true", help="read --out and print the report")
    ap.add_argument("--export-bank", default=None, help="write a training bank (reach rows, subsampled) to this file")
    ap.add_argument("--bank-n", type=int, default=8192)
    gpu_play.add_game_args(ap)
    a = ap.parse_args()
    if not a.report_only:
        rec = Recorder()
        W = a.matches
        # play() builds the option layer; blue = team 0 in the first half of the worlds (sides swapped after)
        import mjlab_microduck.football.options as O
        _init = O.OptionLayer.__init__

        def _hook(self, *args, **kw):          # learn which robots are blue (hierarchical) when the layer is built
            _init(self, *args, **kw)
            rec.blue_is = kw["walker_of"] == 0 if kw.get("walker_of") is not None else None
        O.OptionLayer.__init__ = _hook
        s, _ = gpu_play.play(a.blue, a.red, W, a.duration, a.seed, ll_callback=rec, **gpu_play.game_kw(a))
        print(gpu_play.fmt(f"{a.blue} vs {a.red}", s), flush=True)
        d = rec.result()
        d["meta"] = dict(blue=a.blue, red=a.red, matches=W, duration=a.duration, seed=a.seed, walker=a.walker,
                         box_x=BOX_X, box_y=BOX_Y, fields="see record_kick_starts.py docstring")
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save(d, a.out)
        print(f"saved {len(d['states'])} states -> {a.out}")
    d = torch.load(a.out)
    print(d["meta"])
    br = d["ball_rel"]
    reach = (br[:, 0] > 0.0) & (br[:, 0] < 0.30) & (br[:, 1].abs() < 0.15)
    hier = d["team_hier"]
    report(d, torch.ones(len(br), dtype=torch.bool), "all near-ball decision points")
    report(d, reach, "reach zone x 0..0.30, |y| < 0.15 (= hier_team's dribble box)")
    report(d, reach & hier, "reach zone, hierarchical side")
    report(d, reach & hier & (d["phase"] == 1), "reach zone, hierarchical side, while DRIBBLING")
    report(d, reach & ~hier, "reach zone, walk-only side")
    if a.export_bank:
        # training rows: ball in reach (x 0.05..0.30, |y| <= 0.13: the BallKickReach game_box), both sides
        keep = ((br[:, 0] >= 0.05) & (br[:, 0] <= 0.30) & (br[:, 1].abs() <= 0.13)).nonzero().squeeze(1)
        g = torch.Generator().manual_seed(0)
        pick = keep[torch.randperm(len(keep), generator=g)[:a.bank_n]]
        bank = {k: d[k][pick].clone() for k in ("states", "ball_rel", "ball_vel", "aim_goal")}
        bank["phase"], bank["team_hier"] = d["phase"][pick].clone(), d["team_hier"][pick].clone()
        bank["meta"] = dict(d["meta"], source=a.out, rows=len(pick), of=len(keep),
                            filter="ball_rel x 0.05..0.30, |y| <= 0.13")
        torch.save(bank, a.export_bank)
        print(f"bank: {len(pick)} of {len(keep)} reach rows -> {a.export_bank}")
