#!/usr/bin/env bash
# CPU smoke test of train_clean.py on the existing 10-trial pool and a geometry-only
# truth_extra: tiny batch, 100 epochs, gate on (vs loo_vs_chi.make_full_fn), NFW alone.
#SBATCH --job-name=cd_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/smoke_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
COMMON=(--pool clean_experiments/fire_sims_v2/loo_inputs/pool_count_t10.npz
        --extra $D/smoke/truth_extra_geometry_only.npz
        --outdir $D/smoke/results --params-dir $D/smoke/params)
.venv/bin/python $D/train_clean.py "${COMMON[@]}" --nfw-alone
.venv/bin/python $D/train_clean.py "${COMMON[@]}" --gate --n-list 50 --chunks 0 \
    --chunk-size 1 --members 2 --epochs 200 --seg 50 --eval-batch 4
.venv/bin/python $D/train_clean.py "${COMMON[@]}" --n-list 75 --chunks 1 \
    --chunk-size 1 --members 3 --epochs 100 --seg 50 --eval-batch 4
