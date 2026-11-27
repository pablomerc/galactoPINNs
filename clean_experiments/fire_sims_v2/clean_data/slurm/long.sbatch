#!/usr/bin/env bash
# Convergence diagnostic: catalog chunk 0 (10 catalogs x 10 members) at a few n, trained to
# EPOCHS (default 10000) with metrics every 50 epochs. Same seeds and deterministic ops as the
# production run, so the first 2500 epochs reproduce it. Separate outdir: never mixes with
# results/. Array task id -> n = N_LIST[id].
#SBATCH --job-name=cd_long
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/long_%A_%a.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
N_LIST=(2000 1000 500 200 50)
EPOCHS=${EPOCHS:-10000}
N=${N_LIST[${SLURM_ARRAY_TASK_ID:-0}]}
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
echo "host $(hostname) n=$N epochs=$EPOCHS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/train_clean.py --n-list "$N" --chunks 0 --epochs "$EPOCHS" \
    --outdir $D/results_long --params-dir /orcd/data/mki_aryeh/001/pablomer/galactopinns_clean_data/params_long
