#!/usr/bin/env bash
# Density along the Sun-GC line and the +-7, +-14 deg lines (eval_lines.py): particle truth on the
# CPU, then every saved model's Gauss fluxes on one GPU. Gated; finished outputs are skipped.
# From the galactoPINNs repo root:
#   sbatch -p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:l40s:1 \
#       clean_experiments/fire_sims_v2/clean_data/slurm/lines.sbatch
#SBATCH --job-name=cd_lines
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/lines_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/lines_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "clean_data lines of sight (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "^\[gate\]|^\[done\]|^\[truth\] wrote|FAILED|Error" $LOG | tail -12)"' EXIT

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/eval_lines.py
