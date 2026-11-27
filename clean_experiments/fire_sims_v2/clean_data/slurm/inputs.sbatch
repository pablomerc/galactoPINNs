#!/usr/bin/env bash
# Clean-data inputs (CPU): the 100-trial mock pool (mock_catalog/build_pool.py, unchanged),
# then build_inputs.py (pool gate, rotation-curve truth, line-sphere densities).
# Submitted by clean_data/run_all.sh from the galactoPINNs repo root.
#SBATCH --job-name=cd_inputs
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/inputs_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/inputs_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "clean_data inputs (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "^\[gate\]|^\[done\]|union of|wrote|v_c\(" $LOG | head -24)"' EXIT

export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK JAX_PLATFORMS=cpu
M12I=/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim/m12i
TRUTH=clean_experiments/fire_sims_v2/loo_inputs/truth_old1gyr.npz
POOL=$D/inputs/pool_count_t100.npz
echo "host $(hostname) cpus $SLURM_CPUS_PER_TASK"
if [ ! -f "$POOL" ]; then
    .venv/bin/python clean_experiments/mock_catalog/build_pool.py --n-trials 100 \
        --particles $M12I/particles.npz --truth $TRUTH --out $D/inputs/pool_count_t100.tmp.npz
    mv $D/inputs/pool_count_t100.tmp.npz "$POOL"
fi
.venv/bin/python $D/build_inputs.py --particles $M12I/particles.npz --truth $TRUTH
