#!/usr/bin/env bash
# Vector fields for color_plot/flow_colors.ipynb (build_fields.py): FIRE m12i tree-summed truth on three
# Sun-centred 240^2 planes, then the realistic-noise n = 50 / 2000 chi-stop models on the same points (CPU
# JAX, seconds). Finished stages are skipped. From the galactoPINNs repo root:
#   sbatch -p mit_normal -A mit_amf_advanced_cpu -q mit_amf_advanced_cpu clean_experiments/color_plot/fields.sbatch
#SBATCH --job-name=flow_fields
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=clean_experiments/color_plot/logs/fields_%j.log
set -eo pipefail
D=clean_experiments/color_plot
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/fields_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "color_plot fields (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "^\[gate\]|^\[pick\]|^wrote|FAILED|Error" $LOG | tail -8)"' EXIT

export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK JAX_PLATFORMS=cpu
echo "host $(hostname) cpus $SLURM_CPUS_PER_TASK"
.venv/bin/python $D/build_fields.py "$@"
