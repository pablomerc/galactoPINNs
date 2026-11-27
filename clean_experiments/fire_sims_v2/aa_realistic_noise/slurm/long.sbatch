#!/usr/bin/env bash
# Convergence diagnostic (twin of clean_data/slurm/long.sbatch): catalog chunk 0 (10 catalogs x
# 10 members) at n = 1000/200/50, trained to EPOCHS (default 10000). Same seeds and deterministic
# ops as the production run, so the first 2500 epochs reproduce results/shards/. Separate outdir
# and params dir: never mixes with results/. Array task id -> n = N_LIST[id]. Only failures post
# to Discord. Figure: long_convergence.py.
#SBATCH --job-name=rn_long
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/long_%A_%a.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
N_LIST=(1000 200 50)
EPOCHS=${EPOCHS:-10000}
ID=${SLURM_ARRAY_TASK_ID:-0}
N=${N_LIST[$ID]}
LOG=$D/logs/long_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${ID}.log
trap 'rc=$?; [ $rc -eq 0 ] || $NOTIFY "realistic_noise long task ${SLURM_ARRAY_JOB_ID:-}_$ID (n=$N) FAILED rc=$rc on $(hostname)
$(tail -n 4 $LOG)"' EXIT

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
echo "host $(hostname) n=$N epochs=$EPOCHS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/train_noisy.py --n-list "$N" --chunks 0 --epochs "$EPOCHS" \
    --outdir $D/results_long --params-dir /orcd/data/mki_aryeh/001/pablomer/galactopinns_realistic_noise/params_long
