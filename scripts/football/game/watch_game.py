#!/usr/bin/env python3
"""Watch a football match in the browser: simulate on the GPU, then replay in viser (mjviser).

  uv run scripts/football/game/watch_game.py --blue hier --red scripted --walker avgvx-guard \
      [--worlds 4] [--duration 60] [--seed 7000] [--port 8082] [--n-per-team 3] [--red-walker velstand]

Simulates --worlds matches of --duration s with gpu_play's controllers (hier*, scripted, stand, random or a
checkpoint), records every robot and the ball at 50 Hz, then serves a replay at http://<host>:<port>. The
"world" slider picks the match; the panel shows the score, the clock, and each robot's option phase
(walk / dribble / lineup / settle / kick / recover, + getup) for teams on the option layer. Blue = team 0
attacks +x in world 0..W/2-1 (sides swap in the other half, as in gpu_play). GPU0 only.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab_microduck.football import field as F  # noqa: E402
from mjlab_microduck.football.options import PHASE_NAMES  # noqa: E402
import gpu_play  # noqa: E402


def record(a):
    """Run the matches through gpu_play.play with a per-50 Hz-step callback that records qpos."""
    frames, phases, recov, scores = [], [], [], []
    env_box = {}
    orig_make_env = gpu_play.make_env

    def make_env(*args, **kw):
        env = orig_make_env(*args, **kw)
        env_box["env"] = env
        ph = env.phys
        orig_ll = ph.ll_step

        def ll_step():
            orig_ll()
            frames.append(ph.qpos.detach().cpu().numpy().astype(np.float32))
            lay = ph.option_layer
            phases.append(lay.phase.cpu().numpy().astype(np.int8) if lay is not None
                          else np.zeros((ph.W, ph.n), np.int8))
            recov.append(ph.recovering.cpu().numpy())
            scores.append(env.score.cpu().numpy().copy())
        ph.ll_step = ll_step
        return env

    gpu_play.make_env = make_env
    kw = gpu_play.game_kw(a)
    s, _ = gpu_play.play(a.blue, a.red, a.worlds, a.duration, a.seed, blue_walker=a.blue_walker,
                         red_walker=a.red_walker, **kw)
    print(gpu_play.fmt(f"{a.blue} vs {a.red}", s), flush=True)
    sk = gpu_play.fmt_skills(s)
    if sk:
        print(sk, flush=True)
    return env_box["env"], np.stack(frames), np.stack(phases), np.stack(recov), np.stack(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", default="hier")
    ap.add_argument("--red", default="scripted")
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--port", type=int, default=8082)
    gpu_play.add_game_args(ap)
    ap.add_argument("--blue-walker", default=None)
    ap.add_argument("--red-walker", default=None)
    a = ap.parse_args()
    if a.worlds % 2:
        a.worlds += 1                                     # gpu_play swaps sides in the second half
    with torch.no_grad():
        env, Q, P, Rc, S = record(a)
    print(f"recorded {Q.shape[0]} frames x {Q.shape[1]} worlds", flush=True)

    import viser
    from mjviser.viewer import Viewer

    model = env.phys.cpu.model
    data = mujoco.MjData(model)
    npt, W = env.npt, Q.shape[1]
    state = dict(k=0, world=0)

    def show():
        f = min(state["k"] // 4, Q.shape[0] - 1)          # 200 Hz viewer steps, 50 Hz frames
        data.qpos[:] = Q[f, state["world"]]
        mujoco.mj_forward(model, data)
        return f

    def step_fn(m, d):
        state["k"] = (state["k"] + 1) % (4 * Q.shape[0])
        show()

    def reset_fn(m, d):
        state["k"] = 0
        show()

    server = viser.ViserServer(host="0.0.0.0", port=a.port)
    hud = server.gui.add_markdown("")
    wsl = server.gui.add_slider("world", min=0, max=W - 1, step=1, initial_value=0)

    @wsl.on_update
    def _(_):
        state["world"] = int(wsl.value)

    viewer = Viewer(model, data, step_fn=step_fn, reset_fn=reset_fn, server=server)
    show()

    def hud_loop():
        while True:
            f = min(state["k"] // 4, Q.shape[0] - 1)
            w = state["world"]
            swap = w >= W // 2
            blue_team = 1 if swap else 0
            sc = S[f, w]
            lines = [f"**{a.blue} (blue) vs {a.red} (red)**, world {w}, t = {f * 0.02:5.1f} s",
                     f"score blue {sc[blue_team]} : {sc[1 - blue_team]} red  (blue = team {blue_team}, "
                     f"attacks {'-x' if swap else '+x'})"]
            for r in range(2 * npt):
                team = "blue" if (r // npt) == blue_team else "red"
                ph = "getup" if Rc[f, w, r] else PHASE_NAMES[int(P[f, w, r])]
                lines.append(f"- robot {r} ({team}): {ph}")
            hud.content = "  \n".join(lines)
            time.sleep(0.2)

    import threading
    threading.Thread(target=hud_loop, daemon=True).start()
    print(f"viewer: http://localhost:{a.port}  (or the Tailscale host name)", flush=True)
    viewer.run()


if __name__ == "__main__":
    main()
