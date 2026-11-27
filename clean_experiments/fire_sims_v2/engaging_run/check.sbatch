#!/usr/bin/env bash
# AGENT_loo_vs_chi.md step 2 on Engaging: n=20,50 x trials 0-1, writing a reference
# JSON of the probe numbers. MODE=gpu (H200) or MODE=cpu (the substitute CPU
# reference, since loo_inputs/ref_cpu_n20-50_t0-1.json is not in the repo yet).
# Submit from the repo root; partition/account/gres/cpus are given on the command line.
#SBATCH --mem=32G
#SBATCH --output=clean_experiments/fire_sims_v2/logs/loo_check_%x_%j.log
set -eo pipefail
MODE=${MODE:?set MODE=gpu or MODE=cpu}
D=clean_experiments/fire_sims_v2
NOTIFY=$D/engaging_run/notify.sh
LOG=$D/logs/loo_check_${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "loo_vs_chi step-2 [$MODE] job $SLURM_JOB_ID ended rc=$rc on $(hostname)
$(grep -E "^n=|^total|^\[ref\]|max rel diff|epoch .* ref" $LOG | sed "s/  */ /g" | head -40)"' EXIT

REF=$D/loo_inputs/ref_cpu_n20-50_t0-1.json
CHECK=(); [ -f "$REF" ] && CHECK=(--check-ref "$REF")
if [ "$MODE" = gpu ]; then
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"   # as in slurm/loo_vs_chi.sbatch
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    .venv/bin/python -c "import jax; print(jax.devices()); assert jax.default_backend() == 'gpu'"
else
    export JAX_PLATFORMS=cpu
fi
echo "host $(hostname) mode $MODE cpus $SLURM_CPUS_PER_TASK"
OUT=$D/results_loo_vs_chi_${MODE}check
.venv/bin/python $D/loo_vs_chi.py --n-list 20,50 --trials 0-1 "${CHECK[@]}" \
    --write-ref $OUT/ref_${MODE}_engaging_n20-50_t0-1.json --outdir $OUT
