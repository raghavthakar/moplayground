#!/bin/bash
# Submit the SMORL cross-domain baseline vs migration split matrix.
#
# Per domain (W&B group smorl-<domain>, project SMORL):
#   baseline + e30%-f70% + e40%-f60% + e50%-f50%, seeds 0-4  -> 20 jobs
#
# Budgets / thresholds (config defaults):
#   walker    100M  thr 250x10
#   hopper    100M  thr 50x50   (skips finished baseline + e50-f50 seeds 0-4)
#   cheetah   100M  thr 90x240
#   ant       300M  thr 450x650
#   humanoid  300M  thr 70x40
#
# Charts: filter Group = smorl-<domain>, Job type in {baseline, finetune},
# color/group by variant, Y = eval/hypervolume, X = Step.
#
# On the HPC login node:
#   bash scripts/slurm/submit_smorl_domain_splits.sh
#
# Preview one domain:
#   DOMAIN=hopper python -m scripts.migration_sweep --list \
#     --base config/morlax/mohopper_sparse_migration_100m.yaml \
#     --total-m 100 --splits "30,70;40,60;50,50" --seeds 0,1,2,3,4 \
#     --threshold 50,50 --group smorl-hopper

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
JOB="${SCRIPT_DIR}/run_smorl_domain_splits.sh"

submit() {
    local domain=$1
    local time_limit=$2
    echo "sbatch smorl-${domain} --array=0-19 --time=${time_limit}"
    sbatch --array=0-19 --job-name="smorl-${domain}" --time="${time_limit}" \
        --export=ALL,DOMAIN="${domain}" \
        "${JOB}"
}

# 100M domains ~8h; 300M domains get a longer wall clock.
submit walker   0-08:00:00
submit hopper   0-08:00:00
submit cheetah  0-08:00:00
submit ant      0-16:00:00
submit humanoid 0-16:00:00

echo
echo "Submitted 5 domains x 20 cells = 100 array tasks."
echo "Hopper cells baseline-100m / e50-f50 seeds 0-4 skip if run_meta.json exists."
echo "W&B groups: smorl-{walker,hopper,cheetah,ant,humanoid}"