# Football hierarchy: skills as options

Thesis material (card t_c147b485, 12 Dec 2026). How the team strategy talks to the robot
skills in the GPU football game, what each skill sees, when an option ends, and what the
tournament measures. Code: `src/mjlab_microduck/football/options.py` (option layer),
`hier_team.py` (scripted hierarchical team), `scripts/football/game/gpu_play.py`
(tournaments), `skill_check.py` (skills inside the game vs their exams),
`getup_check.py` (get-up / board-stuck metrics). Tests: `tests/test_football_options.py`.

## Layers

| Layer | Rate | What | Where |
|---|---|---|---|
| Team strategy | 5 Hz (0.2 s) | per robot: an option + its parameter | scripted `hier_team.py`; walk-only scripted / learned HL in `gpu_env.py`, `train_gpu.py` |
| Option layer | 50 Hz | runs each robot's option: line-up controller, phase machine, command blocks, termination, counters | `options.OptionLayer` (installed as `GpuFootballPhysics.option_layer`) |
| Skill policies | 50 Hz | legacy 61D -> 14 MLPs (obs normalizer inside) | walker, get-up, DribbleDir, kick |
| Physics | 200 Hz | MuJoCo Warp, BAM XL330 + 15-30 ms command delay, production model, mouth closed | `gpu_physics.py` |

Without an option layer (`option_layer = None`, the default) the game is exactly the
walk-only game of the bare-agent import: every robot runs the walker on one of 12 twists.
An option layer whose robots all WALK reproduces it bit for bit (CPU warp test).

## Options (the HL action)

| Option | Parameter | Skill | Lifetime | Ends itself when |
|---|---|---|---|---|
| WALK | one of the 12 game twists | walker (avgvx@299 / velstand) | 1 HL step | - |
| DRIBBLE | world target point | DribbleDir@499 | 1 HL step, re-requested | ball > 0.5 m from the robot (`dribble_lost`), fall |
| KICK | world target point | scripted line-up on the walker, then kick B@999 | until done | line-up timeout 6 s, ball > 0.6 m (`ball_gone`), fall; cancel only during the line-up (`interrupted`) |
| (get-up) | - | pollen-stand@9750 | automatic | upright again (hysteresis 25 / 10 deg); never inside a running kick |

KICK phases: LINEUP (P-controller to the kick spot behind the ball, facing the target; orbit
round the ball if on the wrong side; the walker's dead-zone floors) -> SETTLE 0.3 s ->
gate (ball <= 5 cm from the spot, yaw <= 20 deg, else LINEUP again) -> KICK (kick policy,
>= 4.5 s and upright, <= 8 s) -> RECOVER 0.5 s standing -> WALK.

SMDP view for a learned selector: WALK and DRIBBLE are one-step options (0.2 s), KICK is a
temporally extended option (typically 1-8 s); the selector decides only for robots whose
option is free (`OptionLayer.committed()`), and its discount for a KICK decision is
gamma^(duration).

## What each skill observes (61D, command block 48:61 = twist 3 | head 4 | body 6)

| Skill | twist (48:51) | head (51:55) | body |
|---|---|---|---|
| walker | HL twist (board guard applied if the walker has one) | 0 | 0 |
| get-up | 0 | 0 | 0 |
| DribbleDir | speed * max(cos e, 0) * (cos e, sin e), clip(e, +-1); e = heading(ball -> target) - yaw, speed 0.2 | [ball x, ball y] in the yaw frame, visible 1, age 0 | 0 |
| kick B | 0 | 0.25 * [ex, ey, 0.2 * aim, 0]; (ex, ey) = ball - kick spot (0.105, -0.042) at kick start + 1 cm noise, held | 0 |

Kick aim input: ball direction relative to the trunk ~ offset + gain * aim, measured in the
game (`skill_check.py kick-clean`): +2.4 deg + 0.75 * aim. The layer inverts it:
aim = clip((yaw error to the target - 2.4 deg) / 0.75, +-15 deg).

Perception is exact (true ball/robot state, no camera model): DribbleDir's camera/memory
obs is fed "always visible". Modelling FOV / noise is a later card.

## Skill verification in the game (one robot per world, open floor)

| Skill | Game | Its exam (notebook, new model) |
|---|---|---|
| kick B, ball on the spot, aim 0 | +1.7 +- 1.4 deg, peak 1.39 m/s, 0 falls | +4.9 deg, 0 falls |
| kick B, aim +15 / -15 | +14.0 / -8.4 deg | +15.3 / -8.9 deg (error +0.3 / +6.1) |
| kick B, ball +-4 cm sideways | +12.2 / -14.0 deg | +7.5 / -7.4 deg |
| DribbleDir 0..180 deg | ball 0.13-0.14 m/s, 180 deg faced in 4.0 s, kept 100%, 0 falls | 0.14-0.15 m/s, 4.0-4.1 s, 100%, 0 |

Kick travel is not comparable as is: the game ball has rolling friction (condim 6, mu_roll 0.002), the
kick env's ball none (condim 3); with the kick env's ball in the game the kick travels 5.2 m = its exam
(`logs/diag/kick_ball_model_diag.py`, CPU warp). The game kick is ~2x more sensitive to a sideways ball
offset than its exam, with either ball (+-4 cm -> +15 / -13 deg), so the ball contact is NOT the cause;
nor is the gear model (the exam with all-plastic gears, as the game: +6.5 / -7.3 deg, `logs/diag/kick_exam_plastic.log`);
open (start pose after 0.5 s on the walker, mouth -5 deg, solver settings) -> the line-up precision matters.

KICK option end to end (`skill_check.py kick-lineup`, 256 robots, target 3 m away):
see the notebook block "Hierarchical team" for the line-up numbers; from a random side the
scripted line-up needs 5-7 s, which is why the scripted hierarchical team only calls KICK
once its attacker is already behind the ball.

## Body-layer fix: board guard

Board-stuck robots (13% at 60 s with avgvx + pollen-stand) walked face-first into the 20 cm
board, hooked the head over it and lean back ~33 deg. Handing them back to the walker
(with or without a back-off) makes them fall (0.54 -> 3.6-3.8 falls per team-match).
Prevention works: `WalkerSpec.board_guard_m` removes the into-board part of the walk
command within 10 cm of a board (goal mouth exempt). Walker `avgvx-guard`.

## Metrics (gpu_play.py, per match, blue/red after side swaps)

goals, goal difference (+- SEM), win/draw/loss, falls (tilt > 60 deg), possession share,
get-up seconds, and for teams using options: kicks started / requested / launched
(ball 0.25 m from its start), shots on goal (launch line passes within 0.3 m of the
target point), kick goals (goal within 3 s of the team's last launch), kick direction error
(deg), kick ball speed, line-up time / timeouts / ball gone / interrupted, dribbles and
dribble losses, share of robot-time per phase. NaN worlds (physics blow-ups) are counted.

## Tournament (12 Dec 2026; `hier_tournament.py`, tables `tournament_table.py`)

3x2 m pitch, 120 s matches, sides swapped, seeds 7000 and 8000 (the GPU game is not run-to-run
deterministic, so two seeds), 256 or 128 matches per seed. Both teams on `avgvx-guard` unless noted.
Goal difference per match, seed 7000 / 8000 (SEM 0.05-0.19):

| Blue \ red | scripted | scripted (velstand) | stand | random | model_1250 |
|---|---|---|---|---|---|
| walk-only scripted | 0 (symmetric) | +1.65 / +1.87 | +4.46 / +4.60 | +4.37 / +4.21 | -0.97 / -0.99 |
| hier (kick + dribble) | +1.05 / +0.98 | +3.73 / +3.54 | +6.02 / +5.91 | +6.37 / +6.07 | -0.04 / +0.01 |
| hier-kick | +0.02 / +0.09 | | | | |
| hier-dribble | +1.73 / +1.84 | | | | +0.28 / +0.20 |
| hier, kick only <= 0.8 m | +0.95 / +0.78 | | | | |

Team sizes, hier vs scripted: 1v1 +1.47 / +1.63, 2v2 +1.02 / +1.04, 3v3 +1.05 / +0.98.

Findings:
1. The skill hierarchy adds about +1 goal per match over the walk-only scripted team, at every team size,
   and lifts the scripted team from -1.0 to 0.0 (hier) or +0.24 (hier-dribble) against the learned
   walk-only HL (model_1250).
2. The gain is the DRIBBLE skill (DribbleDir carries the ball at ~0.14 m/s and never lost it in a match).
3. The scripted KICK is a net loss in a contested game: line-up ~2 s plus a committed >= 4.5 s kick takes
   the attacker out of play, 56% of launches are within 10 deg of the aim, ~1.3 line-ups per match are
   wasted (timeout / ball gone). Kicks pay against no opposition (vs stand, 4.8 of 6.0 goals follow a kick).
   When to kick is exactly the decision the scripted rules get wrong: a question for a learned selector.
4. Best scripted hierarchical team: `hier-dribble`.

Caveats: one walker; exact perception; kick B is ~2x more sensitive to a sideways ball offset in the game
than in its exam (ball and gear models ruled out); the KICK option's 4.5 s hold time was not tuned.

## Learned skill selector (rough build, card t_9e519da8, 14 Dec 2026)

Code: `football/selector.py` (action interface, obs, decision mask), `football/smdp.py` (SMDP GAE, pure
functions), `scripts/football/game/train_hier_gpu.py` (SMDP PPO self-play), `bc_selector.py` (BC + DAgger
from the scripted hierarchical team), `gpu_play.py --blue <selector ckpt>`. Tests: `tests/test_football_selector.py`.

| Action | Option | Target rule |
|---|---|---|
| 0..11 | WALK | the 12 game twists (`field.ACTIONS`) |
| 12 | DRIBBLE | ball + 1 m along the scripted push direction (= hier_team) |
| 13 | KICK | opponent goal centre (= hier_team) |
| 14 | KICK = pass | the other non-fallen teammate closest to the opponent goal; none -> goal centre |

Obs: game obs (62 actor / 99 critic in 3v3) + own option state (phase one-hot 6 + time in phase / 8 s,
clipped to 1) = 69 / 106. Decision only when the option is free (`not committed()`) and the get-up is
not running the robot; others are sent WALK(stand). Rewards between a robot's decisions are summed with
gamma^i per 0.2 s tick; GAE runs over each robot's decision chain with gamma^k and (gamma lambda)^k.
Episode time-out: bootstrap V(final state); open decision at the rollout end: gamma^k V(state now);
NaN world: the open decision is dropped. With a decision every tick this equals train_gpu's GAE (test).

## Watching

`uv run scripts/football/game/watch_game.py --blue hier --red scripted --walker avgvx-guard --port 8082`
simulates 4 matches on the GPU and replays them in the browser (http://<host>:8082) with each robot's
current option phase in the side panel.
