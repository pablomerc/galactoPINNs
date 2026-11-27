#!/usr/bin/env bash
# clean_ab scaling pilot: MW2022 as published with its own u* (recipe-consistent scaling,
# u* = max|u_pool - u_MW2022|, 11x smaller than the NFW's), n = 2000 / 200 / 50, chunk 0.
#SBATCH --job-name=ab_pilot
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_ab/logs/pilot_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_ab
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/pilot_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "clean_ab u* pilot (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "ms/model-epoch|\[gate\] .*(PASS|FAIL)$" $LOG | sed "s/  */ /g" | cut -c1-230 | head -8)"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
.venv/bin/python $D/train_ab.py --arm mw22 --ustar own --gate --n-list 2000,200,50 --chunks 0
