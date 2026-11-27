#!/usr/bin/env bash
# GPU gate + calibration (one GPU): NFW alone, then the trainer equivalence gate vs
# loo_vs_chi.make_full_fn on the real chunk 0 at the smallest and largest n. Each gate
# run also writes its shard, so the training array skips it. Submitted by run_all.sh.
#SBATCH --job-name=cd_gate
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/gate_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/gate_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "clean_data GPU gate (job $SLURM_JOB_ID) ended rc=$rc on $(hostname)
$(grep -E "NFW alone|ms/model-epoch|\[gate\] n|FAIL|Error" $LOG | sed "s/  */ /g" | head -20)"' EXIT

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
.venv/bin/python -c "import jax; assert jax.default_backend() == 'gpu', jax.devices()"
# only what is missing: NFW alone, and the gate at each n whose chunk-0 shard does not exist
[ -f $D/results/nfw_alone.npz ] || .venv/bin/python $D/train_clean.py --nfw-alone
NS=$(for n in 2000 50; do [ -f $D/results/shards/$(printf "n%04d_c000-009.npz" $n) ] || echo -n "$n,"; done)
[ -n "$NS" ] && .venv/bin/python $D/train_clean.py --gate --n-list "${NS%,}" --chunks 0
echo "gate: done"
