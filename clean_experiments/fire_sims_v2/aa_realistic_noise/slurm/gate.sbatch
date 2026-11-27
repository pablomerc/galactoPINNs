#!/usr/bin/env bash
# GPU gates (one GPU), in order; any failure exits non-zero, so the training array (afterok +
# --kill-on-invalid-dep) is cancelled. Submitted by run_all.sh from the galactoPINNs repo root.
#   1. --check-only   sha pins of the vendored clean code and the production inputs
#   2. --gate-data    (c) labels/invsig/W bit-identical to an independent replay of loo_vs_chi's
#                     noisy path, pairing with the clean twin; (e) final() on the clean params
#                     reproduces the clean shards (hard). n = 2000 and 50, chunk 0, no training
#   3. --gate-loo     (b) LOO replay on the t10 pool: n=50, catalogs 0-9, 300 epochs -> the LOO
#                     e_chi, chi / loss trajectories and chi-stop checkpoints (JSON only)
#   4. --gate         (a) member 0 vs an un-vmapped make_full_fn run with the real W / invsig,
#                     latch consistency for all 100 models; (d) memory. On pass it writes the
#                     production chunk-0 shard (only at each n whose shard is missing), so the
#                     array skips it
#SBATCH --job-name=rn_gate
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/gate_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/gate_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "realistic_noise GPU gate (job $SLURM_JOB_ID) ended rc=$rc on $(hostname)
$(grep -E "\[gate\] gate|\[gate\] FAILED|\[pins\]|ms/model-epoch| FAIL$" $LOG | sed "s/  */ /g" | head -24)
$([ $rc -eq 0 ] || tail -n 3 $LOG)"' EXIT

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
.venv/bin/python -c "import jax; assert jax.default_backend() == 'gpu', jax.devices()"
PY=".venv/bin/python $D/train_noisy.py"
T10=clean_experiments/fire_sims_v2/loo_inputs/pool_count_t10.npz
shard0() { printf "%s/results/shards/n%04d_c000-009.npz" "$D" "$1"; }

$PY --check-only
$PY --gate-data --n-list 2000,50 --chunks 0
$PY --gate-loo --seed-scheme loo --members 1 --pool $T10 --n-list 50 --chunks 0 --chunk-size 10 \
    --epochs 300 --hist-fine-until 300
NS=$(for n in 2000 50; do [ -f "$(shard0 $n)" ] || echo -n "$n,"; done)
if [ -n "$NS" ]; then $PY --gate --n-list "${NS%,}" --chunks 0; fi
for n in 2000 50; do [ -f "$(shard0 $n)" ] || { echo "gate: $(shard0 $n) missing"; exit 1; }; done
echo "gate: done"
