#!/usr/bin/env bash
# clean_ab noisy half, step 1 (CPU): the mw22fit baselines fit to each catalog's NOISY pulsars with
# train_noisy's W weights, all 11 n -> inputs/ab_fit_noisy/n*.npz (~10 s per n after imports).
#SBATCH --job-name=abn_fit
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_ab/logs/noisy_fit_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_ab
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/noisy_fit_${SLURM_JOB_ID}.log
trap 'rc=$?; [ $rc -eq 0 ] || $NOTIFY "clean_ab noisy fits (job $SLURM_JOB_ID) FAILED rc=$rc
$(tail -n 3 $LOG)"' EXIT
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
for n in 50 75 100 150 200 300 500 750 1000 1500 2000; do
    .venv/bin/python $D/fit_ab.py --n $n --family het
done
