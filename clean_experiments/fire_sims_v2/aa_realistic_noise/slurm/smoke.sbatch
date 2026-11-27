#!/usr/bin/env bash
# CPU smoke test of train_noisy.py (every gate at toy scale). Submitted by run_all.sh from the
# galactoPINNs repo root. Writes only under aa_realistic_noise/smoke/.
#   1. --check-only        sha pins of the vendored clean code and the production inputs
#   2. --gate-data         n=50 chunk 0 (100 models): labels/invsig/W vs an independent replay
#                          of loo_vs_chi's noisy path; pairing with the clean twin; eval identity
#                          (informational on CPU: the clean shards come from the GPU)
#   3. --gate-loo          LOO replay, catalogs 0-1 at n=50, 150 epochs: e_chi 94 (or 93) and 16
#   4. --gate              n=50, 1 catalog x 2 members, 200 epochs: member 0 vs make_full_fn
#                          with the real W / invsig, latch consistency, post-hoc chi, Jensen
#SBATCH --job-name=rn_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/smoke_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/smoke_${SLURM_JOB_ID}.log
# (the CPU nodes print a harmless CUDA-plugin traceback per python call: match gate lines only)
trap 'rc=$?; $NOTIFY "realistic_noise CPU smoke (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "\[gate\] gate|\[gate\] FAILED|\[pins\]|ms/model-epoch| FAIL$|SystemExit" $LOG | sed "s/  */ /g" | head -24)
$([ $rc -eq 0 ] || tail -n 3 $LOG)"' EXIT

export JAX_PLATFORMS=cpu OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
SM=$D/smoke
T10=clean_experiments/fire_sims_v2/loo_inputs/pool_count_t10.npz
PY=".venv/bin/python $D/train_noisy.py"
echo "host $(hostname) cpus $SLURM_CPUS_PER_TASK"
$PY --check-only
$PY --gate-data --n-list 50 --chunks 0 --eval-identity-info --outdir $SM/results
$PY --gate-loo --seed-scheme loo --members 1 --pool $T10 --n-list 50 --chunks 0 --chunk-size 2 \
    --epochs 150 --hist-fine-until 150 --outdir $SM/results
$PY --gate --pool $T10 --n-list 50 --chunks 0 --chunk-size 1 --members 2 --epochs 200 \
    --hist-fine-until 100 --eval-batch 4 --outdir $SM/results --params-dir $SM/params
echo "smoke: done"
