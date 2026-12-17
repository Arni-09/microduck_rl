"""3v3 football game on GpuFootballPhysics: torch port of env.py, obs.py, scripted.py.

Semantics are those of the CPU modules (same observation layout and scaling,
same rewards, same kickoff rules, same scripted team), vectorized over W worlds.
tests/test_football_gpu.py checks build_obs_t / scripted_team_t against the
numpy originals on random states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as dfield

import torch

from mjlab_microduck.football import field as F
from mjlab_microduck.football.env import RewardCfg
from mjlab_microduck.football.gpu_physics import GpuFootballPhysics, GpuPhysicsCfg
from mjlab_microduck.football.obs import BALL_VEL_SCALE, POS_SCALE, VEL_SCALE, actor_dim, critic_dim

# The default game (3v3); every function below takes its team size from the state
# tensors ((W, 2 * npt, ...)) and its geometry from a field.Pitch.
NPT = F.N_PER_TEAM
N = 2 * NPT
STAND, FWD, FWD_SLOW, FWD_L, FWD_R, FWD_SL, FWD_SR, TURN_L, TURN_R, BACK = range(10)


# ------------------------------------------------------------------ helpers
def team_frame_t(st, team):
    """World-frame state dict of (W, ...) tensors -> team frame (team 1 rotated 180 deg)."""
    if team == 0:
        return st
    s = dict(st)
    for k in ("pos", "vel", "ball_pos", "ball_vel"):
        s[k] = -st[k]
    s["yaw"] = st["yaw"] + math.pi
    return s


def _rot(c, s, v):
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def _wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


_OBS_CACHE: dict[tuple, tuple] = {}


def _obs_consts(npt: int, L2: float, dev: torch.device):
    key = (npt, L2, str(dev))
    c = _OBS_CACHE.get(key)
    if c is None:
        opp_goal = torch.tensor([L2, 0.0], device=dev)
        own_goal = torch.tensor([-L2, 0.0], device=dev)
        teams = []
        for team in (0, 1):
            mates = list(range(team * npt, (team + 1) * npt))
            opps = list(range((1 - team) * npt, (2 - team) * npt))
            order = torch.tensor(mates + opps, dtype=torch.long, device=dev)
            mi = torch.tensor(mates, dtype=torch.long, device=dev)
            opp_t = torch.tensor(opps, dtype=torch.long, device=dev)
            others = [torch.tensor([j for j in mates if j != i], dtype=torch.long, device=dev) for i in mates]
            teams.append((mates, order, mi, opp_t, others))
        c = (opp_goal, own_goal, teams)
        _OBS_CACHE[key] = c
    return c


def build_obs_t(st, prev_actions, pitch=F.DEFAULT_PITCH):
    """st: world-frame dict, pos (W,n,2) yaw (W,n) vel (W,n,2) fallen (W,n) ball_pos (W,2)
    ball_vel (W,2); prev_actions (W,n) long, n = 2 * npt. Returns actor (W,n,actor_dim(npt)),
    critic (W,n,critic_dim(npt))."""
    Wn, N = st["pos"].shape[:2]
    NPT = N // 2
    dev = st["pos"].device
    actor = torch.zeros(Wn, N, actor_dim(NPT), device=dev)
    critic = torch.zeros(Wn, N, critic_dim(NPT), device=dev)
    opp_goal, own_goal, teams = _obs_consts(NPT, pitch.L2, dev)
    for team in (0, 1):
        s = team_frame_t(st, team)
        mates, order, mi, opp_t, others = teams[team]
        pos, yaw, vel, fallen = s["pos"], s["yaw"], s["vel"], s["fallen"].float()
        b, bv = s["ball_pos"], s["ball_vel"]
        dball = torch.linalg.norm(pos - b[:, None], dim=-1)                     # (W,6)
        glob = torch.cat([
            torch.stack([pos[:, order, 0] * POS_SCALE, pos[:, order, 1] * POS_SCALE,
                         torch.cos(yaw[:, order]), torch.sin(yaw[:, order]), fallen[:, order]], -1).reshape(Wn, -1),
            b * POS_SCALE, bv * BALL_VEL_SCALE], -1)                            # (W, 34)
        P, Y = pos[:, mi], yaw[:, mi]                                           # (W,3,2) (W,3)
        c, si = torch.cos(Y), torch.sin(Y)
        rb = _rot(c, si, b[:, None] - P)
        parts = [P * POS_SCALE, c[..., None], si[..., None],
                 _rot(c, si, vel[:, mi]) * VEL_SCALE, fallen[:, mi, None],
                 rb * POS_SCALE, dball[:, mi, None] * POS_SCALE,
                 (b * POS_SCALE)[:, None].expand(-1, NPT, -1),
                 _rot(c, si, bv[:, None].expand(-1, NPT, -1)) * BALL_VEL_SCALE,
                 (bv * BALL_VEL_SCALE)[:, None].expand(-1, NPT, -1),
                 _rot(c, si, opp_goal - P) * POS_SCALE,
                 _rot(c, si, own_goal - P) * POS_SCALE]
        # Other teammates and opponents, each sorted by distance to the observer.
        for k_i, i in enumerate(mates):
            others_m = others[k_i]
            blocks = []
            for grp in (others_m, opp_t):
                dg = torch.linalg.norm(pos[:, grp] - pos[:, i:i + 1], dim=-1)    # (W,g)
                srt = grp[torch.argsort(dg, dim=-1, stable=True)]                 # (W,g) player ids
                pj = torch.gather(pos, 1, srt[..., None].expand(-1, -1, 2))
                yj = torch.gather(yaw, 1, srt)
                fj = torch.gather(fallen, 1, srt)
                dbj = torch.gather(dball, 1, srt)
                r = _rot(torch.cos(yaw[:, i:i + 1]), torch.sin(yaw[:, i:i + 1]), pj - pos[:, i:i + 1])
                dy = yj - yaw[:, i:i + 1]
                blocks.append(torch.stack([r[..., 0] * POS_SCALE, r[..., 1] * POS_SCALE, torch.cos(dy),
                                           torch.sin(dy), fj, dbj * POS_SCALE], -1).reshape(Wn, 6 * len(grp)))
            rel = torch.cat(blocks, -1)
            onehot = torch.nn.functional.one_hot(prev_actions[:, i], F.N_ACTIONS).float()
            a = torch.cat([torch.cat([p[:, k_i] for p in parts], -1), rel, onehot], -1)
            actor[:, i] = a
            ident = torch.zeros(Wn, NPT, device=dev)
            ident[:, k_i] = 1.0
            critic[:, i] = torch.cat([a, glob, ident], -1)
    return actor, critic


# ------------------------------------------------------------------ scripted team
def goto_action_t(pos, yaw, target, face=None, arrive=0.08, others=None):
    """Vectorized scripted.goto_action. pos/target (B,2), yaw (B,), face (B,2)|None,
    others (B,k,2)|None. Returns (B,) long."""
    d = target - pos
    dist = torch.linalg.norm(d, dim=-1)
    if others is not None:
        steer = d / (dist[:, None] + 1e-9)
        for k in range(others.shape[1]):
            r = pos - others[:, k]
            ro = torch.linalg.norm(r, dim=-1)
            ahead = (-r * steer).sum(-1) > 0
            hit = (ro < 0.35) & ahead & (ro < dist) & (dist >= arrive)
            steer = torch.where(hit[:, None], steer + 0.06 * r / (ro[:, None] ** 2 + 1e-6), steer)
        nd = steer / (torch.linalg.norm(steer, dim=-1, keepdim=True) + 1e-9) * dist[:, None]
        d = torch.where((dist >= arrive)[:, None], nd, d)
    out = torch.full_like(dist, FWD, dtype=torch.long)
    a = _wrap(torch.atan2(d[:, 1], d[:, 0]) - yaw)
    aa = a.abs()
    out = torch.where(aa > 0.12, torch.where(a > 0, FWD_SL, FWD_SR), out)
    out = torch.where(aa > 0.35, torch.where(a > 0, FWD_L, FWD_R), out)
    out = torch.where(aa > 1.0, torch.where(a > 0, TURN_L, TURN_R), out)
    out = torch.where((dist < 0.3) & (aa > 2.4), torch.full_like(out, BACK), out)
    if face is None:
        at = torch.full_like(out, STAND)
    else:
        fd = face - pos
        af = _wrap(torch.atan2(fd[:, 1], fd[:, 0]) - yaw)
        at = torch.where(af.abs() > 0.6, torch.where(af > 0, TURN_L, TURN_R), torch.full_like(out, STAND))
    return torch.where(dist < arrive, at, out)


def _push_direction_t(b, pitch=F.DEFAULT_PITCH):
    """scripted._push_direction toward the +x goal, vectorized: (B,2) -> (B,2)."""
    dev = b.device
    L2, W2 = pitch.L2, pitch.W2
    g = torch.tensor([L2, 0.0], device=dev) - b
    a0 = torch.atan2(g[:, 1], g[:, 0])
    offs = [0.0]
    for da in range(10, 91, 10):
        offs += [math.radians(da), -math.radians(da)]
    offs = torch.tensor(offs, device=dev)
    ang = a0[:, None] + offs[None]
    u = torch.stack([torch.cos(ang), torch.sin(ang)], -1)                         # (B,19,2)
    p = b[:, None] - 0.22 * u
    inside = (p[..., 0].abs() < L2 - 0.12) & (p[..., 1].abs() < W2 - 0.12)
    first = torch.argmax(inside.int(), dim=1)
    chosen = u[torch.arange(len(b), device=dev), first]
    fallback = g / (torch.linalg.norm(g, dim=-1, keepdim=True) + 1e-9)
    return torch.where(inside.any(1)[:, None], chosen, fallback)


def scripted_team_t(st, team, pitch=F.DEFAULT_PITCH):
    """Vectorized scripted.team_actions. st world-frame (W, ...) tensors. Returns (W,npt) long.
    1v1: the one player is the attacker; 2v2: attacker + defender."""
    s = team_frame_t(st, team)
    pos, yaw, fallen, b = s["pos"], s["yaw"], s["fallen"], s["ball_pos"]
    Wn, N = pos.shape[:2]
    NPT = N // 2
    L2, W2 = pitch.L2, pitch.W2
    dev = pos.device
    ar = torch.arange(Wn, device=dev)
    ids = torch.arange(team * NPT, (team + 1) * NPT, device=dev)
    own = torch.tensor([-L2, 0.0], device=dev)
    dball = torch.linalg.norm(pos[:, ids] - b[:, None], dim=-1) + 10.0 * fallen[:, ids].float()
    order = torch.argsort(dball, dim=1, stable=True)                              # local 0..2
    att_l = order[:, 0]
    rest = order[:, 1:]                                                           # (W,2)
    drest = torch.linalg.norm(pos[ar[:, None], ids[rest]] - own, dim=-1)
    rest = torch.gather(rest, 1, torch.argsort(drest, dim=1, stable=True))

    all_idx = torch.arange(N, device=dev)

    def others(gi):  # (W,) global ids -> (W,5,2) other robots in index order
        keep = all_idx[None] != gi[:, None]
        idx = all_idx[None].expand(Wn, -1)[keep].reshape(Wn, N - 1)
        return pos[ar[:, None], idx]

    u = _push_direction_t(b, pitch)
    behind = b - 0.17 * u
    acts = torch.zeros(Wn, NPT, dtype=torch.long, device=dev)

    ga = ids[att_l]
    p, y = pos[ar, ga], yaw[ar, ga]
    to_ball = b - p
    dist = torch.linalg.norm(to_ball, dim=-1)
    aligned = (dist > 1e-6) & (((to_ball / (dist[:, None] + 1e-12)) * u).sum(-1) > math.cos(math.radians(30)))
    perp = torch.stack([-u[:, 1], u[:, 0]], -1)
    side = torch.where(((p - b) * perp).sum(-1) > 0, 1.0, -1.0)
    tgt = torch.where((aligned & (dist < 0.35))[:, None], b + 0.3 * u,
                      torch.where(((dist < 0.25) & ((-to_ball * u).sum(-1) > 0))[:, None],
                                  b + 0.25 * side[:, None] * perp - 0.1 * u, behind))
    acts[ar, att_l] = goto_action_t(p, y, tgt, arrive=0.0, others=others(ga))

    gm = pitch.goal_w / 2 - 0.05             # defender's lateral range: the goal mouth (0.25 m)
    if NPT >= 2:
        def_l = rest[:, 0]
        gd = ids[def_l]
        tgt_d = torch.stack([torch.full_like(b[:, 0], -L2 + 0.3), torch.clamp(0.5 * b[:, 1], -gm, gm)], -1)
        acts[ar, def_l] = goto_action_t(pos[ar, gd], yaw[ar, gd], tgt_d, face=b, others=others(gd))
    for k in range(1, NPT - 1):               # supporters (one in 3v3)
        sup_l = rest[:, k]
        gs = ids[sup_l]
        tgt_s = torch.stack([torch.clamp(b[:, 0] - 0.5, -L2 + 0.4, L2 - 0.4),
                             torch.clamp(-torch.sign(b[:, 1] + 1e-6) * 0.45, -W2 + 0.2, W2 - 0.2)], -1)
        acts[ar, sup_l] = goto_action_t(pos[ar, gs], yaw[ar, gs], tgt_s, face=b, others=others(gs))
    return acts



# ------------------------------------------------------------------ layouts
def random_layout_t(k, gen, device, n=N, pitch=F.DEFAULT_PITCH):
    """Vectorized env._random_layout: scattered players + ball for k worlds. Each player
    takes the first of 100 candidates > 0.3 m from all earlier players (else the last
    candidate), the ball the first candidate > 0.2 m from every player. Returns
    players (k, n, 3) (x, y, yaw) and ball (k, 2)."""
    N, L2, W2 = n, pitch.L2, pitch.W2
    rand = lambda *sh: torch.rand(*sh, generator=gen, device=device)
    pts = torch.zeros(k, N, 3, device=device)
    ar = torch.arange(k, device=device)
    last = torch.full_like(ar, 99)
    for i in range(N):
        cand = torch.stack([(rand(k, 100) * 2 - 1) * (L2 - 0.2), (rand(k, 100) * 2 - 1) * (W2 - 0.2)], -1)
        if i == 0:
            pick = torch.zeros_like(ar)
        else:
            ok = torch.linalg.norm(cand[:, :, None] - pts[:, None, :i, :2], dim=-1).min(-1).values > 0.3
            pick = torch.where(ok.any(1), torch.argmax(ok.int(), 1), last)
        pts[:, i, :2] = cand[ar, pick]
        pts[:, i, 2] = (rand(k) * 2 - 1) * math.pi
    cand = torch.stack([(rand(k, 100) * 2 - 1) * (L2 - 0.3), (rand(k, 100) * 2 - 1) * (W2 - 0.2)], -1)
    ok = torch.linalg.norm(cand[:, :, None] - pts[:, None, :, :2], dim=-1).min(-1).values > 0.2
    pick = torch.where(ok.any(1), torch.argmax(ok.int(), 1), last)
    return pts, cand[ar, pick]


def _random_layout_check(k, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    p, b = random_layout_t(k, g, "cpu")
    return p.numpy(), b.numpy()

# ------------------------------------------------------------------ the game
@dataclass
class GpuEnvCfg:
    episode_s: float = 60.0
    physics: GpuPhysicsCfg = dfield(default_factory=GpuPhysicsCfg)
    reward: RewardCfg = dfield(default_factory=RewardCfg)
    random_kickoff_prob: float = 0.5
    stagger: bool = True          # spread episode starts so resets don't all land on one step
    actions: tuple | None = None  # twist per discrete action; None = field.ACTIONS (velstand-calibrated)


class GpuFootballEnv:
    def __init__(self, cfg: GpuEnvCfg = GpuEnvCfg()):
        self.cfg = cfg
        self.phys = GpuFootballPhysics(cfg.physics)
        self.W, self.dev = self.phys.W, self.phys.device
        self.npt = NPT = cfg.physics.n_per_team
        self.N = N = 2 * NPT
        self.pitch = cfg.physics.pitch
        acts = F.ACTIONS if cfg.actions is None else cfg.actions
        assert len(acts) == F.N_ACTIONS, f"the action set must keep {F.N_ACTIONS} entries (policy output size)"
        self.actions = torch.as_tensor(acts, dtype=torch.float32, device=self.dev)
        self.max_steps = int(round(cfg.episode_s / F.HL_DT))
        self.t = torch.zeros(self.W, dtype=torch.long, device=self.dev)
        self.score = torch.zeros(self.W, 2, dtype=torch.long, device=self.dev)
        self.prev_actions = torch.zeros(self.W, N, dtype=torch.long, device=self.dev)
        self.team_of = torch.tensor([0] * NPT + [1] * NPT, device=self.dev)
        self._goals = torch.tensor([[self.pitch.L2, 0.0], [-self.pitch.L2, 0.0]], device=self.dev)
        self._team_off = torch.tensor([0, NPT], dtype=torch.long, device=self.dev)
        self._ar_2 = torch.arange(2, device=self.dev)
        self._phi_b = torch.zeros(self.W, 2, device=self.dev)
        self._phi_a = torch.zeros(self.W, 2, device=self.dev)
        self._closest = torch.zeros(self.W, 2, dtype=torch.long, device=self.dev)

    # ----------------------------------------------------------------
    def _random_layout(self, k):
        return random_layout_t(k, self.phys.gen, self.dev, self.N, self.pitch)

    def _kickoff(self, ids, random_ok, forward=True):
        """Reset worlds ids (long). random_ok: bool tensor (k,) — random layout allowed."""
        if len(ids) == 0:
            return
        use_rand = random_ok & (self.phys.rand(len(ids)) < self.cfg.random_kickoff_prob)
        players = self.phys.kickoff_positions(len(ids))
        ball = torch.zeros(len(ids), 2, device=self.dev)
        if use_rand.any():
            rp, rb = self._random_layout(len(ids))
            players = torch.where(use_rand[:, None, None], rp, players)
            ball = torch.where(use_rand[:, None], rb, ball)
        self.phys.reset(ids, players=players, ball=ball, forward=forward)
        self.prev_actions[ids] = 0

    def _potentials(self, st):
        """(phi_b (W,2), phi_a (W,2), closest (W,2) global ids). Distances are frame-invariant;
        the ball potential in team t's frame is -|ball - that team's target goal|."""
        b = st["ball_pos"]
        phi_b = -torch.linalg.norm(b[:, None] - self._goals[None], dim=-1)
        d = torch.linalg.norm(st["pos"] - b[:, None], dim=-1) + 5.0 * st["fallen"].float()
        d = d.reshape(-1, 2, self.npt)
        phi_a = -d.min(-1).values
        closest = d.argmin(-1) + self._team_off
        return phi_b, phi_a, closest

    def _refresh_potentials(self, mask=None):
        st = self.phys.state()
        pb, pa, cl = self._potentials(st)
        if mask is None:
            self._phi_b, self._phi_a, self._closest = pb, pa, cl
        else:
            m = mask[:, None]
            self._phi_b = torch.where(m, pb, self._phi_b)
            self._phi_a = torch.where(m, pa, self._phi_a)
            self._closest = torch.where(m, cl, self._closest)

    def reset_all(self):
        ids = torch.arange(self.W, device=self.dev)
        self.score.zero_()
        self._kickoff(ids, torch.ones(self.W, dtype=torch.bool, device=self.dev))
        self.t.zero_()
        if self.cfg.stagger:
            self.t = torch.randint(0, self.max_steps, (self.W,), generator=self.phys.gen, device=self.dev)
        self._refresh_potentials()
        return self.observe()

    def reset_worlds(self, ids):
        """Start a new episode in worlds ids (time-limit reset)."""
        if len(ids) == 0:
            return
        self.score[ids] = 0
        self.t[ids] = 0
        self._kickoff(ids, torch.ones(len(ids), dtype=torch.bool, device=self.dev), forward=False)
        m = torch.zeros(self.W, dtype=torch.bool, device=self.dev)
        m[ids] = True
        self._refresh_potentials(m)

    def observe(self):
        self._state = self.phys.state()
        return build_obs_t(self._state, self.prev_actions, self.pitch)

    def observe_ids(self, ids, obs, cobs):
        """Recompute obs, cobs (in-place) and refresh self._state only for worlds `ids`."""
        if len(ids) == 0:
            return obs, cobs
        st_full = self.phys.state()
        self._state = st_full
        st_sub = {k: v[ids] for k, v in st_full.items()}
        a_sub, c_sub = build_obs_t(st_sub, self.prev_actions[ids], self.pitch)
        obs[ids] = a_sub
        cobs[ids] = c_sub
        return obs, cobs

    def state(self):
        return self._state

    def step(self, actions, callback=None):
        """actions (W,6) long. Returns obs, cobs, rew (W,6), done (W,) bool, info dict.
        Done worlds are NOT reset (call reset_worlds after reading the final obs)."""
        rc = self.cfg.reward
        was_fallen = self._state["fallen"]
        twists = self.actions[actions]
        goal = self.phys.hl_step(twists, callback=callback)
        self.prev_actions = actions.clone()
        self.t += 1
        st = self.phys.state()
        NPT = self.npt
        g = goal != 0
        # ---- goal worlds
        scorer = torch.where(goal > 0, 0, 1)
        team_scored = self.team_of[None] == scorer[:, None]                            # (W,6)
        r_goal = torch.where(team_scored, rc.goal, -rc.goal)
        tgt = torch.where(self._ar_2[None] == scorer[:, None], 0.0, -self.pitch.length)  # (W,2)
        r_goal = r_goal + rc.ball * (rc.gamma * tgt - self._phi_b)[:, self.team_of]
        self.score[g, scorer[g]] += 1
        # ---- ordinary worlds
        pb, pa, cl = self._potentials(st)
        r_play = rc.ball * (rc.gamma * pb - self._phi_b)[:, self.team_of]
        appr = rc.approach * (rc.gamma * pa - self._phi_a)                              # (W,2)
        r_play = r_play.scatter_add(1, self._closest, appr)
        newly = st["fallen"] & ~was_fallen
        r_play = r_play - rc.fall * newly.float()
        r = torch.where(g[:, None], r_goal, r_play)
        info = dict(goal=goal, falls_team=torch.where(g[:, None], 0, newly.reshape(-1, 2, NPT).sum(-1)))
        # potentials of non-goal worlds advance; goal worlds kick off and restart the chain
        self._phi_b, self._phi_a, self._closest = pb, pa, cl
        gids = torch.nonzero(g).squeeze(1)
        if len(gids):
            self._kickoff(gids, torch.zeros(len(gids), dtype=torch.bool, device=self.dev), forward=False)
            self._refresh_potentials(g)
        done = self.t >= self.max_steps
        obs, cobs = self.observe()
        # NaN guard: a world whose physics blew up (non-finite state) ends its episode here with zero
        # reward and zeroed observations; the caller's reset_worlds rewrites its whole state. Same
        # practice as the mjlab envs' nan_state termination. Counted in info["nan_worlds"].
        bad = ~(torch.isfinite(obs).flatten(1).all(1) & torch.isfinite(cobs).flatten(1).all(1)
                & torch.isfinite(r).all(1))
        if bad.any():
            r = torch.where(bad[:, None], 0.0, r)
            obs = torch.where(bad[:, None, None], 0.0, obs)
            cobs = torch.where(bad[:, None, None], 0.0, cobs)
            done = done | bad
        info["nan_worlds"] = bad
        info["score"] = self.score.clone()
        return obs, cobs, r, done, info
