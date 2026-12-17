# Compute Backends for Microduck Football Training

All three backends share **one** private checkpoint & artifact hub on Hugging Face:
- **Checkpoints & run outputs:** `Arni09/microduck-football-stage` (private model repo; outputs go to `runs/<run-name>/`)
- **Source snapshots (HF Jobs & Colab):** `Arni09/mjlab-microduck-src` (private dataset repo)

This lets you train locally, on HF Jobs, and on Google Colab interchangeably, and pull every run back into `football/runs/<run-name>/` for unified evaluation with `gpu_play.py`.

## Which backend to use for what

| Backend | Hardware | Typical speed (2v2, 4096w) | Disconnect risk | Best for |
|---|---|---:|---|---|
| **Local GPU 0** | RTX 5080 (16 GB) | **~16.3 s/it** (~68 min / 250 it) | None | Fast iteration, debugging, smoke tests, `gpu_play` evals, video renders, single 250-it runs |
| **Local GPU 1** | RTX PRO 4000 Blackwell (24 GB) | Fast (when idle) | None (shared with local LLM) | Second parallel local run when the local LLM isn't running (`--gpu 1`; VRAM guard refuses if >2 GB used) |
| **HF Jobs** | `l4x1` / `l40sx1` / `a100-large` / `h100x1` | L4 slower than 5080; L40S/A100 faster | Low (managed timeout, auto-uploads) | **Multi-seed sweeps (3–5 seeds in parallel)**, long overnight runs, final thesis tables, full skill retrains |
| **Google Colab** | L4 / A100 (via Pro credits) | Good on A100; avoid T4 | Medium (idle/12–24 h cutoff; uploads every 25 it) | Burning Pro credits on extra 1–3 h ablation arms, quick interactive checks, or overflow when HF/local are busy |

> Because `sim.step()` (MuJoCo Warp Newton solver) is ~91% of wall time, single-GPU runs scale directly with GPU physics throughput, and **running arms/seeds in parallel** gives the biggest total speedup.

## One-time setup

### 1. Hugging Face token (needed for HF Jobs AND Colab checkpoint sync)
The cached token from Dec 8 (`microduck nash training`) is **read-only**. Create a **fine-grained** token at https://huggingface.co/settings/tokens with:
- Write access to `Arni09/microduck-football-stage` and `Arni09/mjlab-microduck-src` (or "Write access to repos")
- **Jobs** permission (to submit HF Jobs)

Then log in locally:
```bash
hf auth login
# verify:
uv run python -c "from huggingface_hub import HfApi; print(HfApi().whoami()['auth'])"
```

Stage the shared skill checkpoints + latest source tarball (run `push-src` again whenever you make new local commits before starting a Colab job; `submit` uploads a fresh tarball automatically):
```bash
uv run python scripts/football/game/hf_train_hier.py stage --run-name init -- \
  --init football/runs/selector2v2-bc-hierdyn-s1/model_0.pt
uv run python scripts/football/game/hf_train_hier.py push-src
```

### 2. Google Colab
1. Upload/open `notebooks/colab_train_hier.ipynb` in Google Colab.
2. Open the **Secrets** sidebar (key icon) → add `HF_TOKEN` (same write token) and enable notebook access.
3. Choose **Runtime → Change runtime type → A100** (or **L4**).
4. Keep `SOURCE_MODE = "hf_tarball"` (no GitHub push needed) and `UPLOAD_EVERY = 25`.

### 3. Local GPUs
No extra setup — use `scripts/football/game/run_local.sh` (includes a VRAM guard so you won't crash a running job or local LLM, and optional `--tmux`).

## Pulling any remote run (HF Jobs or Colab) back locally

```bash
uv run python scripts/football/game/hf_train_hier.py pull --run-name <RUN_NAME>
# lands in football/runs/<RUN_NAME>/{log.csv,cfg.json,train.log,model_*.pt}
```

## Step 3: 4-way KL ablation (ready-to-run commands)

Common flags (`2v2`, `2.4×1.6 m`, `critic_warmup=15`, `lineup_commit_s=0.6`):
```bash
COMMON="--iters 250 --seed 1 --n-per-team 2 --pitch 2.4 1.6 0.5 --walker avgvx-guard --kick-mode reach --opp-scripted hier-dribble --critic-warmup 15 --lineup-commit-s 0.6 --save-every 50"
BC="football/runs/selector2v2-bc-hierdyn-s1/model_0.pt"
```

1. **Arm A — Control (`beta=0.05` constant, Forward KL) → Local GPU 0 (~68 min):**
   ```bash
   scripts/football/game/run_local.sh --run-name sel2v2-kl-ctrl-s1 --gpu 0 --tmux -- \
     $COMMON --init $BC --anchor-kl-mode forward --anchor-beta 0.05
   ```
2. **Arm B — No KL leash (`beta=0.0`) → HF Jobs (or Local GPU 1 if idle):**
   ```bash
   uv run python scripts/football/game/hf_train_hier.py submit \
     --run-name sel2v2-kl-beta0-s1 --flavor l40sx1 --timeout 3h -- \
     $COMMON --init $BC --anchor-beta 0.0
   ```
3. **Arm C — Annealed Reverse KL (`beta: 0.02 → 0.0`) → HF Jobs:**
   ```bash
   uv run python scripts/football/game/hf_train_hier.py submit \
     --run-name sel2v2-kl-revdecay-s1 --flavor l40sx1 --timeout 3h -- \
     $COMMON --init $BC --anchor-kl-mode reverse --anchor-beta 0.02 --anchor-beta-final 0.0
   ```
4. **Arm D — Pure from-scratch self-play (no BC / no `--init`) → HF Jobs (or Colab A100 with `FROM_SCRATCH=True`):**
   ```bash
   uv run python scripts/football/game/hf_train_hier.py submit \
     --run-name sel2v2-scratch-s1 --flavor l40sx1 --timeout 3h -- \
     $COMMON --anchor-beta 0.0
   ```
