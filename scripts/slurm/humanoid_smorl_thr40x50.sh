#!/bin/bash
#SBATCH --time=0-16:00:00
#SBATCH --partition=dgxh,ampere
#SBATCH --mem=32G
#SBATCH -c 12
#SBATCH -G 1
#SBATCH --job-name=smorl-humanoid-40x50
#SBATCH --output=smorl-humanoid-40x50_%A_%a.out
# baseline-300m + e90-f210 + e120-f180 + e150-f150 × seeds 0-4 = 20 cells.
#SBATCH --array=0-19

# Test the SMORL domain-split matrix on MOHumanoid at thr 40x50
# (speed=40, energy=50). Same protocol as submit_smorl_domain_splits.sh:
#   300M total, 30/40/50% explore splits, 5 seeds, num_evals=61.
# W&B project SMORL, group smorl-humanoid (filter Group=smorl-humanoid;
# further filter tag thr=40x50 if other humanoid thresholds are present).
#
# Submit from the moplayground checkout on the login node:
#   sbatch scripts/slurm/humanoid_smorl_thr40x50.sh
# Preview:
#   python -m scripts.migration_sweep --list \
#     --base config/morlax/mohumanoid_sparse_migration_100m.yaml \
#     --total-m 300 --splits "90,210;120,180;150,150" --seeds 0,1,2,3,4 \
#     --threshold 40,50 --num-evals 61 --group smorl-humanoid

set -euo pipefail

ENV_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL
CODE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/moplayground
BASE=config/morlax/mohumanoid_sparse_migration_100m.yaml
TOTAL_M=300
SPLITS="90,210;120,180;150,150"
SEEDS="0,1,2,3,4"
THRESHOLD="40,50"
NUM_EVALS=61
GROUP=smorl-humanoid
SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_300m/humanoid/thr40x50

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
echo "Humanoid thr40x50  Group: ${GROUP}"
echo "SaveDir: ${SAVE_DIR}"
echo "Budget: ${TOTAL_M}M  Splits: ${SPLITS}  Seeds: ${SEEDS}  num_evals: ${NUM_EVALS}"
nvidia-smi -L || true

"${ENV_DIR}/bin/python" -m scripts.migration_sweep \
    --base "${BASE}" \
    --save-dir "${SAVE_DIR}" \
    --group "${GROUP}" \
    --threshold "${THRESHOLD}" \
    --total-m "${TOTAL_M}" \
    --splits "${SPLITS}" \
    --num-evals "${NUM_EVALS}" \
    --seeds "${SEEDS}" \
    --index "${INDEX}" \
    --skip-existing
