#!/bin/bash
#SBATCH -o ../watch_folder/%x_%j.out  # output file (%j expands to jobID)
#SBATCH -N 1                          # Total number of nodes requested
#SBATCH --get-user-env                # retrieve the users login environment
#SBATCH --mem=64000                   # server memory requested (per node)
#SBATCH -t 960:00:00                  # Time limit (hh:mm:ss)
#SBATCH --constraint="[a100|a6000|a5000|3090]"
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                  # Type/number of GPUs needed
#SBATCH --open-mode=append            # Do not overwrite logs
#SBATCH --requeue                     # Requeue upon preemption

<<comment
#  Usage:
cd scripts/
DIFFUSION=<absorbing_state|uniform>
PROP=<qed|ring_count>
sbatch \
  --export=ALL,DIFFUSION=${DIFFUSION},PROP=${PROP} \
  --job-name=train_qm9_classifier_${PROP}_${DIFFUSION} \
  train_qm9_classifier.sh
comment

DIFFUSION="absorbing_state"
PROP="qed"

# Setup environment
export NCCL_P2P_LEVEL=NVL
export HYDRA_FULL_ERROR=1

# Expecting:
#  - DIFFUSION (absorbing_state or uniform)
#  - PROP (qed or ring_count)
if [ -z "${DIFFUSION}" ]; then
  echo "DIFFUSION is not set"
  exit 1
fi
if [ -z "${PROP}" ]; then
  echo "PROP is not set"
  exit 1
fi
T=0
# RUN_NAME="${PROP}_${DIFFUSION}_T-${T}"
RUN_NAME="${PROP}_no_diffusion"

# To enable preemption re-loading, set `hydra.run.dir` or
CUDA_VISIBLE_DEVICES=$1 python main.py \
  mode=train_classifier \
  diffusion=${DIFFUSION} \
  T=${T} \
  data=qm9 \
  data.label_col="${PROP}" \
  data.label_col_pctile=90 \
  data.num_classes=2 \
  loader.global_batch_size=512 \
  loader.eval_global_batch_size=512 \
  classifier_backbone=dit \
  classifier_model=tiny-classifier \
  model.length=32 \
  optim.lr=3e-4 \
  lr_scheduler=constant_warmup \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5_000 \
  callbacks.checkpoint_monitor.monitor=val/cross_entropy \
  trainer.val_check_interval=1.0 \
  trainer.max_steps=25_000 \
  wandb.group=train_classifier \
  wandb.name="qm9-classifier_${RUN_NAME}" \
  classifier_diffusion=none \
  hydra.run.dir="${PWD}/outputs/qm9/classifier/${RUN_NAME}"