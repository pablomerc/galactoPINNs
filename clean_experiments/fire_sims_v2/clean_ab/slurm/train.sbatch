#!/usr/bin/env bash
# clean_ab training array, one GPU per task; task id -> (arm, n), all 10 chunks of that n
# (largest n first). Finished shards are skipped (chunk 0 at n = 2000 / 50 comes from the gate),
# so resubmitting any task is safe. Only failures post to Discord.
#SBATCH --job-name=ab_train
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_ab/logs/train_%A_%a.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_ab
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
ARMS=(mw22 mw22m12i mw22fit)
N_LIST=(2000 1500 1000 750 500 300 200 150 100 75 50)
ID=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$((ID / ${#N_LIST[@]}))]}
N=${N_LIST[$((ID % ${#N_LIST[@]}))]}
LOG=$D/logs/train_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${ID}.log
trap 'rc=$?; [ $rc -eq 0 ] || $NOTIFY "clean_ab train task ${SLURM_ARRAY_JOB_ID:-}_$ID ($ARM n=$N) FAILED rc=$rc on $(hostname)
$(tail -n 4 $LOG)"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export JAX_PLATFORMS=cuda   # a broken GPU (cuInit CUDA_ERROR_UNKNOWN, node3006) must fail the task, not fall back to CPU
echo "host $(hostname) task $ID -> arm $ARM n=$N"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/train_ab.py --arm "$ARM" --n-list "$N" --chunks 0-9
