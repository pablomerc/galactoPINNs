#!/usr/bin/env bash
# clean_ab noisy half, step 3: training array, one GPU per task; task id -> (ab, group of n),
# 3 ab x 5 groups = 15 tasks (MaxSubmitPU = 64 is shared with the clean array). Groups pair large
# and small n so tasks take similar times. All 10 chunks of each n; finished shards are skipped.
#SBATCH --job-name=abn_train
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_ab/logs/noisy_train_%A_%a.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_ab
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
ABS=(mw22 mw22m12i mw22fit)
GROUPS_N=("2000,50" "1500,75" "1000,100" "750,150" "500,300,200")
ID=${SLURM_ARRAY_TASK_ID:-0}
AB=${ABS[$((ID / ${#GROUPS_N[@]}))]}
NL=${GROUPS_N[$((ID % ${#GROUPS_N[@]}))]}
LOG=$D/logs/noisy_train_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${ID}.log
trap 'rc=$?; [ $rc -eq 0 ] || $NOTIFY "clean_ab NOISY train task ${SLURM_ARRAY_JOB_ID:-}_$ID ($AB n=$NL) FAILED rc=$rc on $(hostname)
$(tail -n 4 $LOG)"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export JAX_PLATFORMS=cuda   # a broken GPU (cuInit CUDA_ERROR_UNKNOWN, node3006) must fail the task, not fall back to CPU
echo "host $(hostname) task $ID -> ab $AB n=$NL"
.venv/bin/python $D/train_ab_noisy.py --ab "$AB" --n-list "$NL" --chunks 0-9
