"""Learned skill selector: the team policy that picks an OPTION (football/options.py) per robot.

Action space (15, one categorical per robot, decided every HL step = 0.2 s, only for robots that
are free, see decision_mask):

    0..11  WALK(field.ACTIONS[i])     the 12 game twists, exactly the walk-only game's action
    12     DRIBBLE to goal            DribbleDir toward ball + 1 m along the scripted push direction
                                      (gpu_env._push_direction_t: at the goal, bent off the boards) =
                                      the scripted hierarchical team's dribble target
    13     KICK at goal               KICK(target = opponent goal centre) = hier_team's shot
    14     PASS                       KICK(target = the best-placed teammate, pass_target_t)

DRIBBLE / KICK targets are computed by fixed rules, not chosen by the network: the selector picks
WHAT to do, the rules say where. Pass target rule (pass_target_t): the other teammate, not fallen,
that is closest to the opponent goal centre (team frame); the target point is that robot's
position. No such teammate (1v1, or all others fallen) -> the goal centre (PASS = KICK at goal).

Observation: the 62D (3v3) game obs of the walk-only HL + the robot's option state (7:
phase one-hot + time in phase / 8 s, OptionLayer.option_obs) -> 69D actor, 99 + 7 = 106D critic.
The previous-action one-hot inside the 62D obs holds the WALK twist index sent to the env; a
robot on a skill option or without a decision sends 0 (stand), its phase one-hot tells them apart.

Decisions (SMDP): a robot gets a decision only if its option is not committed (settle / kick /
recover) and the get-up policy is not running it (recovering): the get-up is an automatic option,
a choice made for a robot on its back changes nothing. Robots without a decision are sent
WALK(stand); OptionLayer.request ignores committed robots anyway.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mjlab_microduck.football import field as F
from mjlab_microduck.football import options as O
from mjlab_microduck.football.gpu_env import _push_direction_t, team_frame_t
from mjlab_microduck.football.obs import actor_dim, critic_dim
from mjlab_microduck.football.policy import mlp

N_WALK = F.N_ACTIONS                        # 12
A_DRIBBLE, A_KICK_GOAL, A_PASS = N_WALK, N_WALK + 1, N_WALK + 2
N_OPTIONS = N_WALK + 3                      # 15
OPTION_OBS_DIM = 7
T_PHASE_NORM = 8.0                          # s
DRIBBLE_LOOKAHEAD = 1.0                     # m, = hier_team.HierCfg.dribble_lookahead
ACTION_GROUPS = {"walk": slice(0, N_WALK), "dribble": slice(A_DRIBBLE, A_DRIBBLE + 1),
                 "kick": slice(A_KICK_GOAL, A_KICK_GOAL + 1), "pass": slice(A_PASS, A_PASS + 1)}


def sel_actor_dim(npt=F.N_PER_TEAM):
    return actor_dim(npt) + OPTION_OBS_DIM


def sel_critic_dim(npt=F.N_PER_TEAM):
    return critic_dim(npt) + OPTION_OBS_DIM


class SelectorAC(nn.Module):
    """Actor (69D -> 15 logits) + centralized critic (106D -> 1) for 3v3; same MLPs as policy.ActorCritic."""

    def __init__(self, hidden=(256, 256), n_per_team=F.N_PER_TEAM):
        super().__init__()
        self.n_per_team = n_per_team
        self.actor = mlp(sel_actor_dim(n_per_team), N_OPTIONS, hidden)
        self.critic = mlp(sel_critic_dim(n_per_team), 1, hidden)
        nn.init.zeros_(self.actor[-1].bias)
        self.actor[-1].weight.data.mul_(0.01)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.actor(obs))

    def value(self, cobs):
        return self.critic(cobs).squeeze(-1)


def is_selector_ckpt(path) -> bool:
    try:
        return bool(torch.load(path, map_location="cpu", weights_only=False).get("selector", False))
    except Exception:
        return False


def load_selector(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    assert ck.get("selector"), f"{path} is not a selector checkpoint"
    net = SelectorAC(tuple(ck.get("hidden", (256, 256))), ck.get("n_per_team", F.N_PER_TEAM)).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, ck


def selector_obs(obs, cobs, layer):
    """Append the option state (W, R, 7) to the game's actor / critic obs (W, R, D)."""
    oo = layer.option_obs(T_PHASE_NORM)
    return torch.cat([obs, oo], -1), (None if cobs is None else torch.cat([cobs, oo], -1))


def decision_mask(layer, recovering):
    """(W, R) bool: robots the selector decides for this HL step."""
    return ~layer.committed() & ~recovering


def action_mask(st, dribble_r: float = 0.5, kick_r: float = 0.6):
    """(W, R, N_OPTIONS) bool: True for valid options (WALK always; DRIBBLE within dribble_r;
    KICK_GOAL within kick_r; PASS within kick_r and at least one other upright teammate)."""
    pos, fallen, b = st["pos"], st["fallen"], st["ball_pos"]
    Wn, R = pos.shape[:2]
    npt = R // 2
    dev = pos.device
    bdist = torch.linalg.norm(pos - b[:, None], dim=-1)
    mask = torch.ones((Wn, R, N_OPTIONS), dtype=torch.bool, device=dev)
    mask[..., A_DRIBBLE] = bdist <= dribble_r
    mask[..., A_KICK_GOAL] = bdist <= kick_r
    # Upright teammate check per team
    up = (~fallen).reshape(Wn, 2, npt)
    n_up_team = up.sum(-1, keepdim=True) - up.long()
    has_mate = (n_up_team > 0).reshape(Wn, R)
    mask[..., A_PASS] = (bdist <= kick_r) & has_mate
    return mask


def apply_action_mask(logits, mask):
    """Set disallowed option logits to -1e9 before Categorical / softmax."""
    return logits.masked_fill(~mask, -1e9)


def pass_target_t(st, team, pitch=F.DEFAULT_PITCH):
    """(W, npt, 2) TEAM-frame pass target for every robot of `team`: the other non-fallen teammate
    closest to the opponent goal centre; none -> the goal centre."""
    s = team_frame_t(st, team)
    pos, fallen = s["pos"], s["fallen"]
    Wn, N = pos.shape[:2]
    npt = N // 2
    dev = pos.device
    ids = torch.arange(team * npt, (team + 1) * npt, device=dev)
    P, fl = pos[:, ids], fallen[:, ids]                                        # (W, npt, 2) (W, npt)
    goal = torch.tensor([pitch.L2, 0.0], device=dev)
    dg = torch.linalg.norm(P - goal, dim=-1) + 1e3 * fl.float()                # (W, npt) mate's distance to goal
    cand = dg[:, None, :].expand(-1, npt, -1).clone()                          # [w, i (passer), j (receiver)]
    eye = torch.eye(npt, dtype=torch.bool, device=dev)
    cand[:, eye] = float("inf")
    best = cand.argmin(-1)                                                     # (W, npt)
    ok = torch.gather(cand, 2, best[..., None]).squeeze(-1) < 1e3
    tgt = torch.gather(P, 1, best[..., None].expand(-1, -1, 2))
    return torch.where(ok[..., None], tgt, goal.expand(Wn, npt, 2))


def selector_to_options(a, st, team, pitch=F.DEFAULT_PITCH):
    """a (W, npt) long selector actions of `team` -> walk twist index (W, npt) long (0 for skills),
    option (W, npt) long OPT_*, target (W, npt, 2) WORLD frame (zeros for WALK)."""
    s = team_frame_t(st, team)
    b = s["ball_pos"]
    Wn, npt = a.shape
    dev = a.device
    goal = torch.tensor([pitch.L2, 0.0], device=dev).expand(Wn, npt, 2)
    drib = (b + DRIBBLE_LOOKAHEAD * _push_direction_t(b, pitch))[:, None].expand(-1, npt, -1)
    tgt = torch.zeros(Wn, npt, 2, device=dev)
    tgt = torch.where((a == A_DRIBBLE)[..., None], drib, tgt)
    tgt = torch.where((a == A_KICK_GOAL)[..., None], goal, tgt)
    tgt = torch.where((a == A_PASS)[..., None], pass_target_t(st, team, pitch), tgt)
    if team == 1:
        tgt = -tgt                                                             # team frame -> world
    opt = torch.where(a == A_DRIBBLE, O.OPT_DRIBBLE,
                      torch.where((a == A_KICK_GOAL) | (a == A_PASS), O.OPT_KICK, O.OPT_WALK))
    walk = torch.where(a < N_WALK, a, 0)
    return walk.long(), opt.long(), tgt


def hier_to_selector(acts, opts, tgts=None, team=0, pitch=F.DEFAULT_PITCH):
    """Scripted hierarchical team output (hier_team_t: walk acts, options, WORLD targets) -> selector actions.
    Exact: hier's DRIBBLE target and shot target are the selector's A_DRIBBLE / A_KICK_GOAL rules; a KICK whose target
    is not the opponent goal centre is a pass (hier-*-pass passes to the 2v2 teammate = pass_target_t's choice)."""
    kick = A_KICK_GOAL
    if tgts is not None:
        goal = torch.tensor([pitch.L2 if team == 0 else -pitch.L2, 0.0], device=tgts.device)
        kick = torch.where(torch.linalg.norm(tgts - goal, dim=-1) < 1e-3, A_KICK_GOAL, A_PASS)
    return torch.where(opts == O.OPT_DRIBBLE, A_DRIBBLE, torch.where(opts == O.OPT_KICK, kick, acts)).long()


def apply_actions(layer, act, st, pitch, decide=None):
    """Selector actions for all robots (W, R) -> request the options, return the walk twist
    indices (W, R) for GpuFootballEnv.step. Robots outside `decide` get WALK(stand)."""
    if decide is not None:
        act = torch.where(decide, act, 0)
    npt = act.shape[1] // 2
    w0, o0, g0 = selector_to_options(act[:, :npt], st, 0, pitch)
    w1, o1, g1 = selector_to_options(act[:, npt:], st, 1, pitch)
    layer.request(torch.cat([o0, o1], 1), torch.cat([g0, g1], 1))
    return torch.cat([w0, w1], 1)
