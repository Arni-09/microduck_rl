"""Stage 4 fair test (rl-curriculum.md): every policy, same seeded worlds, one episode per env.

Training reward can't compare heavy-DR vs normal-DR runs (different worlds). Here all
policies face identical worlds: same seed -> same DR draws, same commands, same pushes.
Metrics per (world, policy), over the FIRST episode of each env (20 s max):
  fall%    — episodes ended by a fall (not by the 20 s time-out)
  surv_s   — mean seconds survived
  vel_err  — mean |commanded xy velocity - actual| (m/s) while alive

  uv run python scripts/eval_fixed_worlds.py --num-envs 1024        # needs a GPU
"""

import argparse
import json
from dataclasses import asdict

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from tensordict import TensorDict

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.random import seed_rng
from mjlab_microduck.tasks import microduck_velocity_env_cfg as vcfg

TASK = "Mjlab-Velocity-Flat-MicroDuck"
NS = "equilibre-laboratories"
RUNS = {  # label -> HF checkpoint repo
    **{f"stage2-seed{s}": f"stage2-walk-seed{s}" for s in (1, 2, 3)},
    **{f"{n}-seed{s}": f"{n}-seed{s}" for n in ("hist3", "heavy", "heavy-hist3") for s in (1, 2, 3)},
}
# Module-global overrides applied before building the env cfg (the factory reads them).
WORLDS = {
    "normal": {},  # = the training DR of stage2/hist3
    "heavy": dict(  # = MICRODUCK_HEAVY_DR=1, the training DR of heavy/heavy-hist3
        ENABLE_KP_RANDOMIZATION=True, KP_RANDOMIZATION_RANGE=(0.8, 1.2),
        MASS_INERTIA_RANDOMIZATION_RANGE=(0.85, 1.15), JOINT_FRICTION_RANDOMIZATION_RANGE=(0.6, 1.4),
        ARMATURE_RANDOMIZATION_RANGE=(0.7, 1.3), FOOT_FRICTION_RANGE=(0.5, 1.5),
    ),
    "extreme": dict(  # wider than anything any policy trained on
        ENABLE_KP_RANDOMIZATION=True, KP_RANDOMIZATION_RANGE=(0.7, 1.3),
        MASS_INERTIA_RANDOMIZATION_RANGE=(0.8, 1.2), JOINT_FRICTION_RANDOMIZATION_RANGE=(0.4, 1.6),
        ARMATURE_RANDOMIZATION_RANGE=(0.6, 1.4), FOOT_FRICTION_RANGE=(0.4, 1.6),
    ),
}
SEED = 0
CURRICULUM_STEP = 1400 * 24  # curricula (CoM ±10 mm, head-pose ranges) as at the end of training


def checkpoint(repo: str) -> str:
    path = next(f for f in list_repo_files(f"{NS}/{repo}") if f.endswith("/model_1499.pt"))
    return hf_hub_download(f"{NS}/{repo}", path)


def build_env(world: str, history: int, num_envs: int, device: str) -> RslRlVecEnvWrapper:
    defaults = {k: getattr(vcfg, k) for w in WORLDS.values() for k in w}
    for k, v in {**defaults, **WORLDS[world]}.items():
        setattr(vcfg, k, v)
    try:
        cfg = vcfg.make_microduck_velocity_env_cfg()
    finally:
        for k, v in defaults.items():
            setattr(vcfg, k, v)
    cfg.scene.num_envs = num_envs
    cfg.observations["actor"].history_length = history
    return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))


@torch.inference_mode()
def rollout(env: RslRlVecEnvWrapper, policy) -> dict:
    u = env.unwrapped
    u.common_step_counter = CURRICULUM_STEP
    n = env.num_envs
    obs = TensorDict(u.reset(seed=SEED)[0], batch_size=[n])
    done = torch.zeros(n, dtype=torch.bool, device=env.device)
    fell = torch.zeros_like(done)
    steps = torch.zeros(n, device=env.device)
    err_sum = torch.zeros(n, device=env.device)
    for _ in range(env.max_episode_length + 1):
        cmd = u.command_manager.get_command("twist")[:, :2]
        vel = u.scene["robot"].data.root_link_lin_vel_b[:, :2]
        alive = ~done
        err_sum += torch.where(alive, (cmd - vel).norm(dim=1), 0.0)
        steps += alive.float()
        obs, _, dones, extras = env.step(policy(obs))
        new = dones.bool() & alive
        fell |= new & ~extras["time_outs"].bool()
        done |= new
        if done.all():
            break
    return {
        "fall_pct": 100 * fell.float().mean().item(),
        "surv_s": (steps * u.step_dt).mean().item(),
        "vel_err": (err_sum / steps.clamp(min=1)).mean().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--out", default="eval_fixed_worlds.json")
    ap.add_argument("--upload-to", default=None, help="HF model repo to upload the JSON to")
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    agent_cfg = load_rl_cfg(TASK)
    runner_cls = load_runner_cls(TASK)
    ckpts = {label: checkpoint(repo) for label, repo in RUNS.items()}

    results = []
    for world in WORLDS:
        for label, ckpt in ckpts.items():
            # Fresh seeded env per policy: reusing one env across policies was NOT
            # reproducible (same policy twice -> different falls); fresh env is bit-identical.
            seed_rng(SEED)
            torch.manual_seed(SEED)
            env = build_env(world, 3 if "hist3" in label else 1, args.num_envs, device)
            runner = runner_cls(env, asdict(agent_cfg), device=device)
            runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
            r = {"world": world, "policy": label, **rollout(env, runner.get_inference_policy(device))}
            print("RESULT", json.dumps(r), flush=True)
            results.append(r)
            env.close()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    if args.upload_to:
        from huggingface_hub import HfApi
        HfApi().create_repo(args.upload_to, private=True, exist_ok=True)
        HfApi().upload_file(path_or_fileobj=args.out, path_in_repo=args.out, repo_id=args.upload_to)


if __name__ == "__main__":
    main()
