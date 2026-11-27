#!/usr/bin/env bash
# Stage 2 sigma arm: one GPU per task. Env: SCALE (sigma scale), NLIST (space-separated n values), NGROUP (tasks per n).
# Task id -> n = NLIST[id / NGROUP], chunks = (id % NGROUP)-th block of 10/NGROUP. Finished shards are skipped.
# Submit from the repo root with GPU args, e.g.
#   sbatch -p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:l40s:1 --array=0-21%4 \
#          --export=ALL,SCALE=0.5,NLIST="2000 1500 1000 750 500 300 200 150 100 75 50",NGROUP=2 tensor/stage2/slurm/train.sbatch
#SBATCH --job-name=tt_sig
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=tensor/stage2/logs/train_%A_%a.log
set -eo pipefail
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
read -r -a N_LIST <<< "$NLIST"
NGROUP=${NGROUP:-2}
PER=$((10 / NGROUP))
ID=${SLURM_ARRAY_TASK_ID:-0}
N=${N_LIST[$((ID / NGROUP))]}
C0=$(((ID % NGROUP) * PER)); C1=$((C0 + PER - 1))
G=/orcd/data/mki_aryeh/001/pablomer/galactopinns_tensor
LOG=tensor/stage2/logs/train_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${ID}.log
trap 'rc=$?; [ $rc -eq 0 ] || $NOTIFY "[tensor] sigma-arm task ${SLURM_ARRAY_JOB_ID:-}_$ID (S=$SCALE n=$N chunks $C0-$C1) FAILED rc=$rc
$(tail -n 4 $LOG)"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
echo "host $(hostname) task $ID -> S=$SCALE n=$N chunks $C0-$C1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python tensor/stage2/train_sigma.py --sigma-scale "$SCALE" --n-list "$N" --chunks "$C0-$C1" \
    --outdir $G/results_s$SCALE --params-dir $G/params_s$SCALE ${EXTRA_ARGS:-}
