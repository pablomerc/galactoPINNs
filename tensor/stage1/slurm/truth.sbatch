#!/usr/bin/env bash
# Stage 1A truth (tidal tensor pilot): tree accelerations on Sun / observer / vertical-line spheres, fine rings,
# real-catalog-geometry labels. Submit from the galactoPINNs repo root:
#   sbatch -p ou_mki -C rocky8 tensor/stage1/slurm/truth.sbatch
#SBATCH --job-name=tt_truth
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=tensor/stage1/logs/truth_%j.log
set -eo pipefail
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=tensor/stage1/logs/truth_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "[tensor] Stage-1A truth (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "^\[gate\]|^\[done\]|^  sun R|^  obs R|force midplane" $LOG | head -20)"' EXIT
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK JAX_PLATFORMS=cpu
echo "host $(hostname) cpus $SLURM_CPUS_PER_TASK"
.venv/bin/python tensor/stage1/build_truth.py
