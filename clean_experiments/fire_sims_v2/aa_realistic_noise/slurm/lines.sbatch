#!/usr/bin/env bash
# The realistic-noise models (chi-stop and epoch-2500) on clean_data's lines of sight
# (eval_lines_noisy.py), one GPU. Gated against this run's shards; finished outputs are skipped.
# From the galactoPINNs repo root:
#   sbatch -p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:l40s:1 \
#       clean_experiments/fire_sims_v2/aa_realistic_noise/slurm/lines.sbatch
#SBATCH --job-name=rn_lines
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/lines_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/lines_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "realistic_noise lines of sight (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "^\[gate\]|^\[done\]|FAILED|Error" $LOG | tail -8)"' EXIT

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/eval_lines_noisy.py
