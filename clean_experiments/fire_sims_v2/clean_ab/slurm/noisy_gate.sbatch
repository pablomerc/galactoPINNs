#!/usr/bin/env bash
# clean_ab noisy half, step 2 (one GPU): gates in order; any failure cancels the array (afterok).
#   1. ab nfw, n=50 chunk 0: hist / chi / chi_ens / e_chi / crossed == the aa_realistic_noise shard
#   2. ab mw22 / mw22m12i / mw22fit, n=2000 and 50 chunk 0: vmapped == train_noisy trainer (2 updates),
#      stacked-rest == direct model, baseline alone == fit_ab.py; on pass: the production chunk-0 shards
#SBATCH --job-name=abn_gate
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_ab/logs/noisy_gate_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_ab
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/noisy_gate_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "clean_ab NOISY gate (job $SLURM_JOB_ID) ended rc=$rc on $(hostname)
$(grep -E "\[gate\] gate_.*(PASS|FAIL)$|ms/model-epoch" $LOG | sed "s/  */ /g" | cut -c1-230 | head -16)
$([ $rc -eq 0 ] || tail -n 3 $LOG)"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
PY=".venv/bin/python $D/train_ab_noisy.py"
$PY --ab nfw --gate --n-list 50 --chunks 0
for ab in mw22 mw22m12i mw22fit; do $PY --ab $ab --gate --n-list 2000,50 --chunks 0; done
