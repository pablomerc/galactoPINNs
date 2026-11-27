#!/usr/bin/env bash
# Density field maps for the paper (field_maps.py): truth slabs from the m12i particles (CPU), the
# representative n = 2000 chi-stop model + its catalog's members on the same planes (GPU, gated against
# the shard), then the two figures. Finished stage outputs are skipped. From the galactoPINNs repo root:
#   sbatch -p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:l40s:1 \
#       clean_experiments/fire_sims_v2/aa_realistic_noise/slurm/fields.sbatch [--n 50]
# CPU is enough (~1 min of Laplacians): -p mit_normal -A mit_amf_advanced_cpu -q mit_amf_advanced_cpu
#   --cpus-per-task=8 --export=ALL,JAX_PLATFORMS=cpu
#SBATCH --job-name=rn_fields
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/fields_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/fields_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "realistic_noise field maps (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "^\[gate\]|^\[pick\]|^\[plots\]|FAILED|Error" $LOG | tail -8)"' EXIT

export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"   # fail fast on a broken GPU node instead of silently using the CPU
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python $D/field_maps.py "$@"
