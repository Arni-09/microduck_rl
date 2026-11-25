#!/bin/bash
#PBS -N duck_ppo
#PBS -q gpu
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=compute_70:mem=16gb:scratch_local=10gb
#PBS -l walltime=12:00:00
#PBS -m ae
export HOME=/storage/brno2/home/arni
export UV_LINK_MODE=copy
# MetaCentrum gives GPU UUIDs, mjlab wants indices
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | grep -E "${CUDA_VISIBLE_DEVICES//,/|}" | cut -d, -f1 | paste -sd,)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

REPO=/storage/brno2/home/arni/microduck_rl
TASK=${TASK:-Mjlab-Velocity-Flat-MicroDuck}
ITERS=${ITERS:-25000}
# resume: RESUME=<run_dir>/<model_N.pt> (under runs/logs/rsl_rl/<experiment>/); ITERS is then iterations *added*
RESUME=${RESUME:-}

mkdir -p $REPO/runs && cd $REPO/runs
~/.local/bin/uv run --project $REPO train $TASK --env.scene.num-envs 4096 \
  --agent.max-iterations $ITERS --agent.logger tensorboard \
  ${SEED:+--agent.seed $SEED --agent.run-name ${NAME:+$NAME-}seed$SEED} \
  ${RESUME:+--agent.resume True --agent.load-run ${RESUME%/*} --agent.load-checkpoint ${RESUME#*/}} \
  ${EXTRA:-}
