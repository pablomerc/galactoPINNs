#!/usr/bin/env bash
# Realistic-noise training array, one GPU per task. Task id -> (n, group of chunks):
#   n = N_LIST[id / NGROUP] (largest n first, so the longest tasks start first),
#   chunks = the (id % NGROUP)-th block of 10/NGROUP chunks (10 catalogs x 10 members each).
# Finished shards are skipped (chunk 0 at n = 2000 and 50 comes from the GPU gate), so
# resubmitting any task is safe. Only failures post to Discord; finish.sbatch reports the
# whole array. Submitted by run_all.sh (which sets --time = TRAIN_TIME).
#SBATCH --job-name=rn_train
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/train_%A_%a.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
N_LIST=(2000 1500 1000 750 500 300 200 150 100 75 50)
NGROUP=${NGROUP:-2}
PER=$((10 / NGROUP))
ID=${SLURM_ARRAY_TASK_ID:-0}
N=${N_LIST[$((ID / NGROUP))]}
C0=$(((ID % NGROUP) * PER)); C1=$((C0 + PER - 1))
LOG=$D/logs/train_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${ID}.log
trap 'rc=$?; [ $rc -eq 0 ] || $NOTIFY "realistic_noise train task ${SLURM_ARRAY_JOB_ID:-}_$ID (n=$N chunks $C0-$C1) FAILED rc=$rc on $(hostname)
$(tail -n 4 $LOG)"' EXIT

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
echo "host $(hostname) task $ID -> n=$N chunks $C0-$C1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/train_noisy.py --n-list "$N" --chunks "$C0-$C1"
