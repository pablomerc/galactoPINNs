#!/usr/bin/env bash
# Clean-data training array, one GPU per task. Task id -> (n, group of chunks):
#   n = N_LIST[id / NGROUP] (largest n first, so the longest tasks start first),
#   chunks = the (id % NGROUP)-th block of 10/NGROUP chunks (10 catalogs x 10 members each).
# Finished shards are skipped, so resubmitting any task is safe. Submitted by run_all.sh.
#SBATCH --job-name=cd_train
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/train_%A_%a.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
N_LIST=(2000 1500 1000 750 500 300 200 150 100 75 50)
NGROUP=${NGROUP:-2}
PER=$((10 / NGROUP))
ID=${SLURM_ARRAY_TASK_ID:-0}
N=${N_LIST[$((ID / NGROUP))]}
C0=$(((ID % NGROUP) * PER)); C1=$((C0 + PER - 1))
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
echo "host $(hostname) task $ID -> n=$N chunks $C0-$C1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/train_clean.py --n-list "$N" --chunks "$C0-$C1"
