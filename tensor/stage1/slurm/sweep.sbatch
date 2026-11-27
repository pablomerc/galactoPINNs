#!/usr/bin/env bash
# Stage 1B model sweep (no training): one array task per n; clean + chi + end (+ long for its 5 n; NFW-alone on task 0).
# Resumable: finished outputs are skipped. Submit from the galactoPINNs repo root, e.g.
#   sbatch -p ou_mki -C rocky8 --array=0-10 \
#          tensor/stage1/slurm/sweep.sbatch
#SBATCH --job-name=tt_sweep
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=tensor/stage1/logs/sweep_%A_%a.log
set -eo pipefail
N_LIST=(2000 1500 1000 750 500 300 200 150 100 75 50)
ID=${SLURM_ARRAY_TASK_ID:-0}
N=${N_LIST[$ID]}
VARS=clean,chi,end
case $N in 50|200|500|1000|2000) VARS=$VARS,long;; esac
EXTRA=""; [ "$ID" = 0 ] && EXTRA=--nfw
echo "host $(hostname) task $ID -> n=$N variants $VARS $EXTRA"
export JAX_PLATFORMS=cpu
.venv/bin/python tensor/stage1/model_sweep.py --n "$N" --variants "$VARS" $EXTRA
