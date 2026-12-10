#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --partition=dgxh,ampere
#SBATCH --mem=32G
#SBATCH -c 12
#SBATCH -G 1
#SBATCH --output=%x_%A_%a.out

# Slurm body for the SMORL domain budget-split matrix.
# Submit via scripts/slurm/submit_smorl_domain_splits.sh (sets DOMAIN + array).
#
# Per domain: baseline + e30%-f70% + e40%-f60% + e50%-f50%, seeds 0-4 (20 cells).
#   walker / hopper / cheetah : 100M total
#   ant / humanoid            : 300M total (num_evals=61, same 5M cadence)
#
# W&B project SMORL. One group per domain (smorl-<domain>) so filtering the
# group shows every variant/seed for that domain. Color by variant; keep
# job_type in {baseline, finetune} for HV-vs-frames charts.
#
# Hopper reuses the finished thr50x50 save dir: baseline-100m and e50-f50
# seeds 0-4 are skipped via --skip-existing.

set -euo pipefail

if [[ -z "${DOMAIN:-}" ]]; then
    echo "DOMAIN is unset. Submit with --export=ALL,DOMAIN=<walker|hopper|cheetah|ant|humanoid>."
    exit 1
fi

ENV_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL
CODE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/moplayground
SEEDS="0,1,2,3,4"
GROUP="smorl-${DOMAIN}"
INDEX="${SLURM_ARRAY_TASK_ID:-}"

if [[ -z "${INDEX}" ]]; then
    echo "SLURM_ARRAY_TASK_ID is unset. Pass --array=0-19."
    exit 1
fi

case "${DOMAIN}" in
    walker)
        BASE=config/morlax/mowalker_sparse_migration_100m.yaml
        TOTAL_M=100
        SPLITS="30,70;40,60;50,50"
        THRESHOLD="250,10"
        NUM_EVALS=""
        SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_100m/walker/thr250x10
        ;;
    hopper)
        BASE=config/morlax/mohopper_sparse_migration_100m.yaml
        TOTAL_M=100
        SPLITS="30,70;40,60;50,50"
        THRESHOLD="50,50"
        NUM_EVALS=""
        # Same disk root as the finished baseline / e50-f50 smoke so those cells skip.
        SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_100m/hopper/thr50x50
        ;;
    cheetah)
        BASE=config/morlax/mocheetah_sparse_migration_100m.yaml
        TOTAL_M=100
        SPLITS="30,70;40,60;50,50"
        THRESHOLD="90,240"
        NUM_EVALS=""
        SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_100m/cheetah/thr90x240
        ;;
    ant)
        BASE=config/morlax/moant_sparse_migration_100m.yaml
        TOTAL_M=300
        SPLITS="90,210;120,180;150,150"
        THRESHOLD="450,650"
        NUM_EVALS=61
        SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_300m/ant/thr450x650
        ;;
    humanoid)
        BASE=config/morlax/mohumanoid_sparse_migration_100m.yaml
        TOTAL_M=300
        SPLITS="90,210;120,180;150,150"
        THRESHOLD="70,40"
        NUM_EVALS=61
        SAVE_DIR=/nfs/stak/users/thakarr/hpc-share/SMORL/results/smorl_migration_300m/humanoid/thr70x40
        ;;
    *)
        echo "Unknown DOMAIN=${DOMAIN}"
        exit 1
        ;;
esac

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
echo "Domain: ${DOMAIN}  Threshold: [${THRESHOLD}]  Group: ${GROUP}"
echo "SaveDir: ${SAVE_DIR}"
echo "Budget: ${TOTAL_M}M  Splits: ${SPLITS}  Seeds: ${SEEDS}  num_evals: ${NUM_EVALS:-config}"
nvidia-smi -L || true

CMD=(
    "${ENV_DIR}/bin/python" -m scripts.migration_sweep
    --base "${BASE}"
    --save-dir "${SAVE_DIR}"
    --group "${GROUP}"
    --threshold "${THRESHOLD}"
    --total-m "${TOTAL_M}"
    --splits "${SPLITS}"
    --seeds "${SEEDS}"
    --index "${INDEX}"
    --skip-existing
)
if [[ -n "${NUM_EVALS}" ]]; then
    CMD+=(--num-evals "${NUM_EVALS}")
fi
"${CMD[@]}"
