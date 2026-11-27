#!/usr/bin/env bash
# Spot check: retrain n=20,50,200 trial 0 with sigma misreported by f=1.2 and f=0.8.
# Submit from the repo root with the premium GPU flags on the command line.
#SBATCH --job-name=loo_sigmis
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=clean_experiments/fire_sims_v2/logs/loo_sigmis_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2
OUT=$D/results/loo_vs_chi/sigma_misreport/retrain_check
trap 'rc=$?; $D/engaging_run/notify.sh "loo_vs_chi sigma-misreport retrain spot check (job $SLURM_JOB_ID) ended rc=$rc"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"      # as in slurm/loo_vs_chi.sbatch
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for f in 1.2 0.8; do
    .venv/bin/python $D/engaging_run/train_misreported.py --factor $f \
        --n-list 20,50,200 --trials 0 --no-ckpts --outdir $OUT/f$f
done
