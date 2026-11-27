#!/usr/bin/env bash
# Stage 2 sigma arm -> tensor sweep (CPU), one task per n; runs after the training arrays.
#SBATCH --job-name=tt_sweep2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=tensor/stage2/logs/sweep2_%A_%a.log
set -eo pipefail
N_LIST=(3000 2000 1500 1000 750 500 300 200 150 100 75 50)
N=${N_LIST[${SLURM_ARRAY_TASK_ID:-0}]}
VARS=chi05,end05
[ "$N" = 3000 ] && VARS=$VARS,chi1x,end1x
export JAX_PLATFORMS=cpu
echo "host $(hostname) n=$N variants $VARS"
.venv/bin/python tensor/stage1/model_sweep.py --n "$N" --variants "$VARS"
