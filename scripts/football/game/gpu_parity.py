"""GPU-vs-CPU parity probe for football/gpu_physics.py (deterministic: no command delay).

  uv run scripts/football/game/gpu_parity.py [iterations] [ls_iterations]
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # GPU0 only: GPU1 runs the local LLM

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mjlab_microduck.football.gpu_physics import GpuFootballPhysics, GpuPhysicsCfg
from mjlab_microduck.football.physics import FootballPhysics, PhysicsCfg

iters = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ls = int(sys.argv[2]) if len(sys.argv) > 2 else 50

cpu = FootballPhysics(PhysicsCfg(command_delay=False, seed=3))
gpu = GpuFootballPhysics(GpuPhysicsCfg(num_worlds=4, command_delay=False, seed=3, iterations=iters, ls_iterations=ls))
players = cpu.kickoff_positions()
cpu.reset(players=players, ball=(0.1, 0.05))
cpu.bam.vin[:, 0] = 7.4
ids = torch.arange(4, device="cuda:0")
P = torch.as_tensor(players, dtype=torch.float32, device="cuda:0").expand(4, -1, -1).clone()
gpu.reset(ids, players=P, ball=torch.tensor([[0.1, 0.05]] * 4, device="cuda:0"))
gpu.bam.vin[:] = 7.4

# 1. velstand torch vs onnx on the CPU obs
o = cpu._ll_obs()
a_onnx = cpu._ll_fn(o)
a_t = gpu.ll(torch.as_tensor(o, device="cuda:0")).cpu().numpy()
print("velstand max |diff|:", np.abs(a_onnx - a_t).max(), " |a| max", np.abs(a_onnx).max())

# 2. ll obs identical at reset
og = gpu._ll_obs()[0].cpu().numpy()
print("ll obs at reset max |diff|:", np.abs(og - o).max())

# 3. trajectories under a common twist schedule
twists = np.zeros((6, 3), np.float32)
twists[:, 0] = 0.4
twists[1, 2] = 0.8
twists[4, 2] = -0.8
for t_hl in range(15):
    if t_hl == 8:
        twists[:, 0] = 0.0
        twists[:, 2] = 1.0
    cpu.hl_step(twists)
    gpu.hl_step(torch.as_tensor(twists, device="cuda:0").expand(4, -1, -1))
    sc, sg = cpu.state(), gpu.state()
    dpos = np.abs(sg["pos"][0].cpu().numpy() - sc["pos"]).max()
    dyaw = np.abs(np.angle(np.exp(1j * (sg["yaw"][0].cpu().numpy() - sc["yaw"])))).max()
    dw = np.abs(sg["pos"][1:].cpu().numpy() - sg["pos"][0:1].cpu().numpy()).max()
    print(f"t={0.2 * (t_hl + 1):.1f}s pos diff {dpos * 1000:6.1f} mm  yaw diff {np.degrees(dyaw):5.1f} deg  "
          f"| between GPU worlds {dw * 1000:.2f} mm | cpu ncon {cpu.data.ncon} nefc {cpu.data.nefc} "
          f"gpu nefc {gpu.nefc[0].item()} | fallen cpu {sc['fallen'].sum()} gpu {sg['fallen'][0].sum().item()}")

# 4. speed
for W in (512, 2048, 4096):
    del gpu
    torch.cuda.empty_cache()
    gpu = GpuFootballPhysics(GpuPhysicsCfg(num_worlds=W, iterations=iters, ls_iterations=ls))
    ids = torch.arange(W, device="cuda:0")
    gpu.reset(ids)
    tw = torch.zeros(W, 6, 3, device="cuda:0")
    tw[..., 0] = 0.4
    gpu.hl_step(tw)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        gpu.hl_step(tw)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 5
    print(f"W={W}: {dt * 1000:.0f} ms per HL step (0.2 s sim) -> {W * 6 / dt:,.0f} agent-steps/s, "
          f"{W * 0.2 / dt:,.0f}x realtime; max nefc {gpu.nefc.max().item()} / {gpu.efc_type.shape[1]}, "
          f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
