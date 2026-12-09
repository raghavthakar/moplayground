#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --partition=dgxh,ampere
#SBATCH --mem=32G
#SBATCH -c 12
#SBATCH -G 1
#SBATCH --job-name=hopper-base-e50f50
#SBATCH --output=hopper-base-e50f50_%A_%a.out
# baseline-100m + e50-f50 × seeds 0-9 = 20 cells.
#SBATCH --array=0-19

# MOHopper sparse thr50x50 at the standard 100M budget used by the TMLR
# baseline-vs-migration matrix (see run_100m_baseline_vs_migration.sh).
# This is the 50/50 cell of that matrix: cold MORLAX vs 50M explore / 50M
# finetune. Same config, seeds, threshold, and eval cadence as the full
# 100M hopper sweep — just the two cells that answer baseline vs 50/50.
# Logs to W&B project SMORL (scripts/migration_sweep.py).
#
# Matrix:
#   [0-9]  baseline-100m seed0..9
#   [10-19] e50-f50      seed0..9
#
# Submit from the moplayground checkout on the login node:
#   sbatch scripts/slurm/mohopper_baseline_vs_e50f50_100m.sh
# Preview:
#   python -m scripts.migration_sweep --list \
#     --base config/morlax/mohopper_sparse_migration_100m.yaml \
#     --total-m 100 --splits "50,50" --seeds "0,1,2,3,4,5,6,7,8,9" \
#     --threshold 50,50 --group smorl-hopper-thr50x50-100m

set -euo pipefail

ENV_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL
CODE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/moplayground
BASE=config/morlax/mohopper_sparse_migration_100m.yaml
TOTAL_M=100
SPLITS="50,50"
SEEDS="0,1,2,3,4,5,6,7,8,9"
THRESHOLD="50,50"
GROUP=smorl-hopper-thr50x50-100m
SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_100m/hopper/thr50x50

INDEX="${SLURM_ARRAY_TASK_ID:-0}"

module load conda
source activate base
conda activate "${ENV_DIR}"

cd "${CODE_DIR}"
export PYTHONPATH="${CODE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset WANDB_MODE

export WANDB_DATA_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/wandb/data
export WANDB_CACHE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/wandb/cache
export WANDB_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/wandb/runs
mkdir -p "${WANDB_DATA_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DIR}" "${SAVE_DIR}"

echo "Host: $(hostname)"
echo "Job:  ${SLURM_JOB_ID:-local} (array ${SLURM_ARRAY_JOB_ID:-NA} task ${INDEX})"
echo "Base: ${BASE}  Threshold: [${THRESHOLD}]  Group: ${GROUP}"
echo "SaveDir: ${SAVE_DIR}"
echo "Budget: ${TOTAL_M}M  Splits: ${SPLITS}  Seeds: ${SEEDS}  Index: ${INDEX}"
nvidia-smi -L || true

"${ENV_DIR}/bin/python" -m scripts.migration_sweep \
    --base "${BASE}" \
    --save-dir "${SAVE_DIR}" \
    --group "${GROUP}" \
    --threshold "${THRESHOLD}" \
    --total-m "${TOTAL_M}" \
    --splits "${SPLITS}" \
    --seeds "${SEEDS}" \
    --index "${INDEX}" \
    --skip-existing
