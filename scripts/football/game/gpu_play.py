#!/usr/bin/env python3
"""GPU tournament: many full-physics football matches at once (football/gpu_env.py).

Controllers: `scripted`, `stand`, `random`, `hier[-kick|-dribble]`, a checkpoint path (greedy) or
`sample:<path>`; a skill-selector checkpoint (football/selector.py) runs on the option layer. Formation kickoffs, half of the matches with sides swapped.
Every player runs the same low-level walker (--walker, football/walkers.py).
Runs on cuda:0 = GPU0 (CUDA_VISIBLE_DEVICES defaults to 0: GPU1 is the local LLM).

  uv run scripts/football/game/gpu_play.py --blue football/runs/<run>/policy.pt --red scripted \
      --matches 512 --duration 120 --json football/eval/gpu/<tag>.json [--walker avgvx] \
      [--n-per-team 2] [--pitch 3.0 2.0 0.6]

Per match: goals, falls (tilt > 60 deg), possession (share of 0.2 s steps in which the
team's player is the one closest to the ball and within 0.25 m of it), mean ball x,
and the time players spent in the get-up policy (walkers with one).
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab_microduck.football import field as F  # noqa: E402
from mjlab_microduck.football.gpu_env import GpuEnvCfg, GpuFootballEnv, scripted_team_t  # noqa: E402
from mjlab_microduck.football.gpu_physics import GpuPhysicsCfg  # noqa: E402


def kick_mode_for(*specs):
    """'reach' if any controller needs the reach kick (hier-*kick2*, a selector trained with it), else 'lineup'."""
    from mjlab_microduck.football.hier_team import needs_reach_kick
    for sp in specs:
        if needs_reach_kick(sp):
            return "reach"
        if _is_selector(sp):
            path = sp.split(":", 1)[1] if sp.startswith("sample:") else sp
            if torch.load(path, map_location="cpu", weights_only=False).get("kick_mode", "lineup") == "reach":
                return "reach"
    return "lineup"


def _is_selector(spec):
    if spec in ("scripted", "stand", "random") or spec.startswith("hier"):
        return False
    from mjlab_microduck.football.selector import is_selector_ckpt
    return is_selector_ckpt(spec.split(":", 1)[1] if spec.startswith("sample:") else spec)


class Ctl:
    """spec -> callable(state, obs_team (W,npt,D), team) -> (W,npt) long actions.
    `hier[-kick|-dribble][:k=v,...]` = the scripted hierarchical team (football/hier_team.py): it
    also sets self.opts[team] = (options (W,npt), world targets (W,npt,2)) for the option layer."""

    def __init__(self, spec, W, npt, device, seed, pitch=F.DEFAULT_PITCH, layer=None):
        self.spec, self.W, self.npt, self.dev, self.pitch = spec, W, npt, device, pitch
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.cur = {}            # random controller: held primitive per team side
        self.net = None
        self.layer, self.hier, self.opts = layer, None, {}
        self.sel = None
        if spec.startswith("hier"):
            from mjlab_microduck.football.hier_team import hier_cfg
            assert layer is not None, "a hierarchical team needs the option layer"
            self.hier = hier_cfg(spec)
        elif _is_selector(spec):          # learned skill selector (football/selector.py): 69D -> 15 options
            from mjlab_microduck.football.selector import load_selector
            assert layer is not None, "a skill selector needs the option layer"
            path = spec.split(":", 1)[1] if spec.startswith("sample:") else spec
            self.sel, ck = load_selector(path, device)
            assert ck.get("n_per_team", F.N_PER_TEAM) == npt, f"{path} was trained for another team size"
            self.greedy = not spec.startswith("sample:")
        elif spec not in ("scripted", "stand", "random"):
            from mjlab_microduck.football.policy import ActorCritic
            path = spec.split(":", 1)[1] if spec.startswith("sample:") else spec
            ck = torch.load(path, map_location=device, weights_only=False)
            n_ck = ck.get("n_per_team", F.N_PER_TEAM)
            assert n_ck == npt, f"{path} was trained for {n_ck} per team, the game has {npt}"
            self.net = ActorCritic(tuple(ck.get("hidden", (256, 256))), n_ck).to(device)
            self.net.load_state_dict(ck["model"])
            self.net.eval()
            self.greedy = not spec.startswith("sample:")

    @torch.no_grad()
    def __call__(self, st, obs, team):
        if self.hier is not None:
            from mjlab_microduck.football.hier_team import hier_team_t
            acts, o, tg = hier_team_t(st, team, self.pitch, self.layer, self.hier)
            self.opts[team] = (o, tg)
            return acts
        if self.sel is not None:
            from mjlab_microduck.football import selector as S
            sl = slice(team * self.npt, (team + 1) * self.npt)
            logits = self.sel.actor(torch.cat([obs, self.layer.option_obs(S.T_PHASE_NORM)[:, sl]], -1))
            a = logits.argmax(-1) if self.greedy else torch.distributions.Categorical(logits=logits).sample()
            a = torch.where(S.decision_mask(self.layer, self.layer.ph.recovering)[:, sl], a, 0)   # as in training
            walk, o, tg = S.selector_to_options(a, st, team, self.pitch)
            self.opts[team] = (o, tg)
            return walk
        if self.spec == "scripted":
            return scripted_team_t(st, team, self.pitch)
        if self.spec == "stand":
            return torch.zeros(self.W, self.npt, dtype=torch.long, device=self.dev)
        if self.spec == "random":   # football.policy.RandomCtl: hold a random primitive, switch w.p. 0.1
            # One held primitive per side: the controller is asked for both sides every step
            # (sides are swapped in half the worlds); a shared one switched twice as often.
            new = torch.randint(0, F.N_ACTIONS, (self.W, self.npt), generator=self.gen, device=self.dev)
            if team not in self.cur:
                self.cur[team] = new
            sw = torch.rand(self.W, 1, generator=self.gen, device=self.dev) < 0.1
            self.cur[team] = torch.where(sw, new, self.cur[team])
            return self.cur[team]
        logits = self.net.actor(obs)
        if self.greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()


ROLE_SWITCH_M = 0.3      # m: another robot this much deeper than the current last man takes the role


def make_env(W, duration, seed, device="cuda:0", walker="velstand", n_per_team=F.N_PER_TEAM,
             pitch=F.DEFAULT_PITCH, actions=None):
    return GpuFootballEnv(GpuEnvCfg(episode_s=duration, random_kickoff_prob=0.0, stagger=False, actions=actions,
                                    physics=GpuPhysicsCfg(num_worlds=W, device=device, seed=seed, walker=walker,
                                                          n_per_team=n_per_team, pitch=pitch)))


def play(blue, red, matches, duration, seed=0, device="cuda:0", env=None, blue_walker=None, red_walker=None,
         skill_cfg=None, ll_callback=None, kick_mode=None, **env_kw):
    """Returns (summary dict, per-match list). Worlds [0, matches/2) have blue = team 0,
    the rest blue = team 1 (sides swapped). env_kw: walker, n_per_team, pitch, actions.
    ll_callback(phys) runs after every 50 Hz low-level step (diagnostics, e.g. fall_diag.py).
    blue_walker / red_walker (default: env_kw walker) give each side its own walker; with them or a
    hierarchical controller (`hier*`) the option layer (football/options.py) runs the robots."""
    W = matches
    walker = env_kw.get("walker", "velstand")
    bw, rw = blue_walker or walker, red_walker or walker
    use_layer = (blue.startswith("hier") or red.startswith("hier") or bw != walker or rw != walker
                 or _is_selector(blue) or _is_selector(red))
    if env is None:
        env = make_env(W, duration, seed, device, **env_kw)
    NPT = env.npt
    swap = torch.arange(W, device=device) >= W // 2
    layer = None
    if use_layer:
        from mjlab_microduck.football.options import OptionLayer, SkillCfg
        team_of = torch.arange(2 * NPT, device=device) // NPT                  # (R,) team of each robot
        blue_is = torch.where(swap[:, None], team_of[None] == 1, team_of[None] == 0)   # (W, R)
        import dataclasses
        sc = skill_cfg or SkillCfg()
        km_b = km_r = None
        # the controllers pick the kick unless --kick-mode says otherwise or a --skill override set kick_mode itself
        # (before 16 Dec any skill_cfg, e.g. --skill / --kick-offset, silently kept the default lineup kick)
        if kick_mode is not None or skill_cfg is None or sc.kick_mode == SkillCfg().kick_mode:
            km_b, km_r = (kick_mode, kick_mode) if kick_mode else (kick_mode_for(blue), kick_mode_for(red))
            sc = dataclasses.replace(sc, kick_mode=km_b if km_b == km_r else "mixed")
        layer = OptionLayer(env.phys, sc, walker_names=(bw, rw),
                            walker_of=torch.where(blue_is, 0, 1), seed=seed)
        if sc.kick_mode == "mixed":       # each side keeps the kick its controller was built / trained for
            layer.reach_of = torch.where(blue_is, km_b == "reach", km_r == "reach")
        env.phys.option_layer = layer
    obs, _ = env.reset_all()
    env.t.zero_()
    env.phys.recover_steps.zero_()
    if layer is not None:
        layer.reset_stats()
    cb = Ctl(blue, W, NPT, device, seed + 1, env.pitch, layer)
    cr = Ctl(red, W, NPT, device, seed + 2, env.pitch, layer)
    dev = device
    falls = torch.zeros(W, 2, device=dev)
    poss = torch.zeros(W, 2, device=dev)
    kick_goals = torch.zeros(W, 2, device=dev)
    nan_w = torch.zeros(W, dtype=torch.bool, device=dev)     # worlds whose physics blew up (frozen from then on)
    ball_x = torch.zeros(W, device=dev)
    # Roles: the "last man" of a team = its robot deepest toward its own goal (team-frame x). deep_n counts each
    # robot's steps as last man; keeper switches (hysteresis ROLE_SWITCH_M: another robot >= 0.3 m deeper) count role
    # changes. One robot last man ~100% of the time = a fixed defender; 1/npt = the role fully shared.
    deep_n = torch.zeros(W, 2, NPT, device=dev)
    keeper = None
    role_sw = torch.zeros(W, 2, device=dev)
    steps = int(round(duration / F.HL_DT))
    for _ in range(steps):
        st = env.state()
        depth = torch.stack([st["pos"][:, :NPT, 0], -st["pos"][:, NPT:, 0]], 1)        # (W, 2, NPT), low = deep
        deepest = depth.argmin(-1)
        deep_n += torch.nn.functional.one_hot(deepest, NPT).float()
        if keeper is None:
            keeper = deepest.clone()
        sw = depth.min(-1).values < depth.gather(-1, keeper[..., None]).squeeze(-1) - ROLE_SWITCH_M
        keeper = torch.where(sw, deepest, keeper)
        role_sw += sw.float()
        a_b0, a_r0 = cb(st, obs[:, :NPT], 0), cr(st, obs[:, :NPT], 0)       # controller playing team 0
        a_b1, a_r1 = cb(st, obs[:, NPT:], 1), cr(st, obs[:, NPT:], 1)       # ... team 1
        t0 = torch.where(swap[:, None], a_r0, a_b0)
        t1 = torch.where(swap[:, None], a_b1, a_r1)
        if layer is not None:
            def opt_of(ctl, team):
                if team in ctl.opts:
                    return ctl.opts[team]
                return (torch.zeros(W, NPT, dtype=torch.long, device=dev), torch.zeros(W, NPT, 2, device=dev))
            (ob0, gb0), (or0, gr0) = opt_of(cb, 0), opt_of(cr, 0)
            (ob1, gb1), (or1, gr1) = opt_of(cb, 1), opt_of(cr, 1)
            o0, g0 = torch.where(swap[:, None], or0, ob0), torch.where(swap[:, None, None], gr0, gb0)
            o1, g1 = torch.where(swap[:, None], ob1, or1), torch.where(swap[:, None, None], gb1, gr1)
            layer.request(torch.cat([o0, o1], 1), torch.cat([g0, g1], 1))
        d = torch.linalg.norm(st["pos"] - st["ball_pos"][:, None], dim=-1)
        j = d.argmin(1)
        close = d.gather(1, j[:, None]).squeeze(1) < 0.25
        poss[torch.arange(W, device=dev), j // NPT] += close.float()
        ball_x += st["ball_pos"][:, 0]
        obs, _, _, done, info = env.step(torch.cat([t0, t1], 1), callback=ll_callback)
        falls += info["falls_team"].float()
        if "nan_worlds" in info:
            nan_w |= info["nan_worlds"]
        if layer is not None:          # a goal within 3 s of the scoring team's last launched kick
            g = info["goal"]
            scorer = torch.where(g > 0, 0, 1)
            recent = (layer.now - layer.last_launch_t.gather(1, scorer[:, None]).squeeze(1)) < 3.0
            kick_goals[torch.arange(W, device=dev), scorer] += ((g != 0) & recent).float()
    score = env.score.float()
    rec = env.phys.recover_steps.reshape(W, 2, NPT).sum(-1) * 0.02          # s in the get-up policy, per team

    def side(x, blue_side):   # team columns -> blue (0) / red (1)
        return torch.where(swap, x[:, 1 - blue_side], x[:, blue_side])

    blue_g, red_g = side(score, 0), side(score, 1)
    blue_f, red_f = side(falls, 0), side(falls, 1)
    blue_p, red_p = side(poss, 0) / steps, side(poss, 1) / steps
    blue_r, red_r = side(rec, 0), side(rec, 1)
    bx = torch.nan_to_num(torch.where(swap, -ball_x, ball_x) / steps)          # >0: ball in red's half on average
    diff = (blue_g - red_g).cpu().numpy()
    tot_p = float((blue_p + red_p).sum())
    s = dict(matches=W, duration=duration, n_per_team=NPT, nan_worlds=int(nan_w.sum()),
             blue_win=float((blue_g > red_g).float().mean()), draw=float((blue_g == red_g).float().mean()),
             blue_loss=float((blue_g < red_g).float().mean()),
             blue_goals_per_match=float(blue_g.mean()), red_goals_per_match=float(red_g.mean()),
             goal_diff_per_match=float(diff.mean()), goal_diff_sem=float(diff.std(ddof=1) / np.sqrt(W)),
             blue_falls_per_match=float(blue_f.mean()), red_falls_per_match=float(red_f.mean()),
             blue_possession=float(blue_p.mean()), red_possession=float(red_p.mean()),
             blue_possession_share=float(blue_p.sum()) / tot_p if tot_p > 0 else float("nan"),
             blue_getup_s_per_match=float(blue_r.mean()), red_getup_s_per_match=float(red_r.mean()),
             mean_ball_x_blue_attack=float(bx.mean()))
    top = deep_n.max(-1).values / steps                                       # (W, 2) share of the main last man
    for nm, col in (("blue", 0), ("red", 1)):
        s[f"{nm}_roles"] = dict(last_man_top_share=float(side(top, col).mean()),
                                last_man_switches_per_match=float(side(role_sw, col).mean()),
                                fixed_last_man_matches=float((side(top, col) >= 0.9).float().mean()))
    if layer is not None:     # option metrics per side (per match; kicks/dribbles are 0 for walk-only teams)
        L = layer.stats()
        L["kick_goals"] = kick_goals
        hl_robot_steps = steps * F.LL_PER_HL * NPT
        for nm, col in (("blue", 0), ("red", 1)):
            g = {k: side(v, col) for k, v in L.items()}
            n_l = float(g["kicks_launched"].sum())
            mean = float(g["kick_dir_err_sum"].sum()) / max(n_l, 1)
            s[f"{nm}_skills"] = dict(
                walker=bw if col == 0 else rw,
                kick_requests=float(g["kick_requests"].mean()), kicks=float(g["kicks"].mean()),
                kicks_launched=float(g["kicks_launched"].mean()), shots_on_goal=float(g["kicks_on_target"].mean()),
                kick_goals=float(g["kick_goals"].mean()),
                kick_dir_err_mean=mean,
                kick_dir_err_std=max(float(g["kick_dir_err_sq"].sum()) / max(n_l, 1) - mean ** 2, 0.0) ** 0.5,
                kick_dir_within_10_share=float(g["kick_dir_within_10"].sum()) / max(n_l, 1),
                kick_ball_speed=float(g["kick_speed_sum"].sum()) / max(n_l, 1),
                lineup_s_mean=float(g["lineup_s_sum"].sum()) / max(float(g["kicks"].sum()), 1),
                lineup_timeouts=float(g["lineup_timeouts"].mean()), ball_gone=float(g["ball_gone"].mean()),
                interrupted=float(g["interrupted"].mean()), gate_refused=float(g["gate_refused"].mean()),
                fell_in_kick=float(g["fell_in_kick"].mean()),
                dribble_starts=float(g["dribble_starts"].mean()), dribble_lost=float(g["dribble_lost"].mean()),
                fell_in_dribble=float(g["fell_in_dribble"].mean()),
                kick_mode=(layer.cfg.kick_mode if layer.cfg.kick_mode != "mixed" else
                           ((km_b if col == 0 else km_r))), kick_touches=float(g["kick_touches"].mean()),
                kick_no_touch=float(g["kick_no_touch"].mean()),
                kicks_without_approach=float(g["kick_from_spot"].mean()),
                kick_vstar=float(g["kick_vstar_sum"].sum()) / max(float(g["kicks"].sum()), 1),
                kick_launch_v=float(g["kick_launch_v_sum"].sum()) / max(float(g["kick_launch_n"].sum()), 1),
                kick_s_mean=float(g["kick_kick_s_sum"].sum()) / max(float(g["kicks"].sum()), 1),
                kick_turns=float(g["kick_turns"].mean()), turn_timeouts=float(g["turn_timeouts"].mean()),
                turn_left_reach=float(g["turn_left_reach"].mean()),
                turn_s_mean=float(g["turn_s_sum"].sum()) / max(float(g["kick_turns"].sum()), 1),
                time_share={p: float(g[f"steps_{p}"].sum()) / (hl_robot_steps * W) for p in
                            ("walk", "dribble", "lineup", "settle", "kick", "recover")})
    per = [dict(blue_goals=int(b), red_goals=int(r), blue_falls=int(bf), red_falls=int(rf),
                blue_possession=round(float(bp), 4), red_possession=round(float(rp), 4), swapped=bool(w))
           for b, r, bf, rf, bp, rp, w in zip(blue_g.tolist(), red_g.tolist(), blue_f.tolist(), red_f.tolist(),
                                              blue_p.tolist(), red_p.tolist(), swap.tolist())]
    return s, per


def fmt(tag, s):
    return (f"{tag:34s} win {s['blue_win']:.2f} draw {s['draw']:.2f} loss {s['blue_loss']:.2f} | goals "
            f"{s['blue_goals_per_match']:.2f}-{s['red_goals_per_match']:.2f} | diff {s['goal_diff_per_match']:+.2f} "
            f"+- {s['goal_diff_sem']:.2f} | ball_x {s['mean_ball_x_blue_attack']:+.2f} | falls "
            f"{s['blue_falls_per_match']:.2f}-{s['red_falls_per_match']:.2f} | poss "
            f"{s.get('blue_possession_share', float('nan')):.2f} | getup s "
            f"{s.get('blue_getup_s_per_match', 0):.1f}-{s.get('red_getup_s_per_match', 0):.1f} | n={s['matches']}"
            + (f" | NaN worlds {s['nan_worlds']}" if s.get("nan_worlds") else ""))


def fmt_skills(s):
    out = []
    if "blue_roles" in s:
        out.append("  roles (last man = deepest robot): " + " | ".join(
            f"{nm} top {s[f'{nm}_roles']['last_man_top_share']:.2f}, switches "
            f"{s[f'{nm}_roles']['last_man_switches_per_match']:.1f}/match, fixed (>= 0.9) "
            f"{s[f'{nm}_roles']['fixed_last_man_matches']:.0%}" for nm in ("blue", "red")))
    for nm in ("blue", "red"):
        k = s.get(f"{nm}_skills")
        if not k or (k["kick_requests"] == 0 and k["dribble_starts"] == 0):
            continue
        ts = k["time_share"]
        out.append(f"  {nm} skills ({k['walker']}): kicks {k['kicks']:.2f}/match (requests {k['kick_requests']:.2f}, "
                   f"launched {k['kicks_launched']:.2f}, on goal {k['shots_on_goal']:.2f}, kick goals "
                   f"{k['kick_goals']:.2f}; dir err {k['kick_dir_err_mean']:+.1f}±{k['kick_dir_err_std']:.1f} deg, "
                   f"{k['kick_dir_within_10_share']:.0%} within 10 deg, "
                   f"{k['kick_ball_speed']:.2f} m/s; line-up {k['lineup_s_mean']:.1f} s, timeouts "
                   f"{k['lineup_timeouts']:.2f}, ball gone {k['ball_gone']:.2f}, interrupted {k['interrupted']:.2f}, "
                   f"fell {k['fell_in_kick']:.2f}"
                   + (f"; REACH: touches {k['kick_touches']:.2f}, no touch {k['kick_no_touch']:.2f}, no approach "
                      f"{k['kicks_without_approach']:.2f}, v* {k['kick_vstar']:.2f}, launch v {k['kick_launch_v']:.2f}, "
                      f"kick {k['kick_s_mean']:.2f} s" if k.get("kick_mode") == "reach" else "")
                   + (f"; TURN: turns {k['kick_turns']:.2f}, {k['turn_s_mean']:.2f} s, timeouts "
                      f"{k['turn_timeouts']:.2f}, left reach {k['turn_left_reach']:.2f}" if k.get("kick_turns") else "")
                   + f") | dribbles {k['dribble_starts']:.1f}/match (lost "
                   f"{k['dribble_lost']:.2f}, fell {k['fell_in_dribble']:.2f}) | time: "
                   + " ".join(f"{p} {v:.3f}" for p, v in ts.items()))
    return "\n".join(out)


def add_game_args(ap):
    ap.add_argument("--walker", default="velstand", help="football/walkers.py name or a 61D->14 policy file")
    ap.add_argument("--n-per-team", type=int, default=F.N_PER_TEAM)
    ap.add_argument("--pitch", type=float, nargs=3, metavar=("LENGTH", "WIDTH", "GOAL_W"),
                    default=(F.FIELD_L, F.FIELD_W, F.GOAL_W))
    ap.add_argument("--actions", default=None,
                    help="JSON list of 12 [vx, vy, wz] twists replacing field.ACTIONS (a file path or inline)")


def game_kw(a):
    actions = None
    if a.actions:
        actions = json.load(open(a.actions)) if os.path.exists(a.actions) else json.loads(a.actions)
        actions = tuple(tuple(float(v) for v in t) for t in actions)
    return dict(walker=a.walker, n_per_team=a.n_per_team,
                pitch=F.Pitch(length=a.pitch[0], width=a.pitch[1], goal_w=a.pitch[2]), actions=actions)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", required=True)
    ap.add_argument("--red", required=True)
    ap.add_argument("--matches", type=int, default=512)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--json", default=None)
    add_game_args(ap)
    ap.add_argument("--blue-walker", default=None, help="blue side's walker (default --walker); uses the option layer")
    ap.add_argument("--red-walker", default=None, help="red side's walker (default --walker); uses the option layer")
    ap.add_argument("--kick-offset", type=float, default=None, help="SkillCfg.kick_dir_offset_deg")
    ap.add_argument("--kick-gain", type=float, default=None, help="SkillCfg.kick_dir_gain")
    ap.add_argument("--kick-mode", choices=["lineup", "reach"], default=None,
                    help="option-layer KICK (default: reach if a controller needs it, see kick_mode_for)")
    ap.add_argument("--skill", default=None, help="SkillCfg overrides 'key=val,...' (e.g. kick2=<ckpt>,kick2_gain=1.0)")
    a = ap.parse_args()
    skill_cfg = None
    if a.kick_offset is not None or a.kick_gain is not None:
        import dataclasses
        from mjlab_microduck.football.options import SkillCfg
        skill_cfg = dataclasses.replace(SkillCfg(), **{k: v for k, v in (("kick_dir_offset_deg", a.kick_offset),
                                                                          ("kick_dir_gain", a.kick_gain)) if v is not None})
    if a.skill:
        from mjlab_microduck.football.options import SkillCfg, skill_cfg_with
        skill_cfg = skill_cfg_with(skill_cfg or SkillCfg(), a.skill)
    t0 = time.time()
    s, per = play(a.blue, a.red, a.matches, a.duration, a.seed, blue_walker=a.blue_walker, red_walker=a.red_walker,
                  skill_cfg=skill_cfg, kick_mode=a.kick_mode, **game_kw(a))
    s["wall_s"] = time.time() - t0
    print(fmt(f"{a.blue} vs {a.red}", s), f"| {s['wall_s']:.0f} s", flush=True)
    sk = fmt_skills(s)
    if sk:
        print(sk, flush=True)
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(dict(summary=s, args=vars(a), matches=per), open(a.json, "w"), indent=1)
