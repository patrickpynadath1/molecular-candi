#!/bin/bash

# Usage:
# cd scripts/
# MODEL=<ar|mdlm|udlm> PROP=<qed|ring_count> ./train_qm9_guidance.sh

# Setup environment
# cd ../ || exit  # Go to the root directory of the repo
# source setup_env.sh
export NCCL_P2P_LEVEL=NVL
export HYDRA_FULL_ERROR=1


MODEL="udlm"
PROP="qed"

# Validate inputs
if [[ ! "${MODEL}" =~ ^(ar|mdlm|udlm)$ ]]; then
  echo "Error: MODEL must be one of ar, mdlm, udlm (got: ${MODEL})"
  exit 1
fi

if [[ ! "${PROP}" =~ ^(qed|ring_count)$ ]]; then
  echo "Error: PROP must be one of qed, ring_count (got: ${PROP})"
  exit 1
fi

echo "Running training with MODEL=${MODEL}, PROP=${PROP}"

RUN_NAME="${MODEL}_${PROP}"

# Set model-specific parameters
if [ "${MODEL}" = "ar" ]; then
  # AR
  DIFFUSION="absorbing_state"
  PARAMETERIZATION="ar"
  T=0
  TIME_COND=False
  ZERO_RECON_LOSS=False
  sampling_use_cache=False
elif [ "${MODEL}" = "mdlm" ]; then
  # MDLM
  DIFFUSION="absorbing_state"
  PARAMETERIZATION="subs"
  T=0
  TIME_COND=False
  ZERO_RECON_LOSS=False
  sampling_use_cache=True
elif [ "${MODEL}" = "udlm" ]; then
  # UDLM
  DIFFUSION="uniform"
  PARAMETERIZATION="d3pm"
  T=0
  TIME_COND=True
  ZERO_RECON_LOSS=True
  sampling_use_cache=False
fi

# Run training
CUDA_VISIBLE_DEVICES=$1 python main.py \
  diffusion="${DIFFUSION}" \
  parameterization="${PARAMETERIZATION}" \
  T=${T} \
  time_conditioning=${TIME_COND} \
  zero_recon_loss=${ZERO_RECON_LOSS} \
  data=qm9 \
  data.label_col=null \
  data.label_col_pctile=null \
  data.num_classes=null \
  eval.generate_samples=False \
  loader.global_batch_size=512 \
  loader.eval_global_batch_size=512 \
  backbone="dit" \
  model=small \
  model.length=32 \
  optim.lr=3e-4 \
  lr_scheduler=constant_warmup \
  training.guidance=null \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=1_000 \
  training.compute_loss_on_pad_tokens=True \
  training.use_simple_ce_loss=${USE_SIMPLE_CE_LOSS} \
  trainer.max_steps=10_000 \
  trainer.val_check_interval=1.0 \
  wandb.name="qm9_${RUN_NAME}" \
  hydra.run.dir="${PWD}/outputs/qm9_no_guidance/${RUN_NAME}"
