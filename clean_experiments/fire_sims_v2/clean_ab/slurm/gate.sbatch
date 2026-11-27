#!/usr/bin/env bash
# clean_ab GPU gates (one GPU), in order; any failure exits non-zero, so the training array and the
# pilot (afterok + --kill-on-invalid-dep) are cancelled. Submit from the galactoPINNs repo root.
#   1. arm nfw, n=50 chunk 0: the per-model-AB trainer reproduces the clean shard (hist at epochs
#      49/99 to 1e-4; late epochs + final outputs reported as info) and clean nfw_alone.npz
#   2. arms mw22 / mw22m12i / mw22fit, n=2000 and 50 chunk 0: stacked-AB model == direct model,
#      baseline alone == fit_ab.py; on pass these write the production chunk-0 shards
#SBATCH --job-name=ab_gate
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_ab/logs/gate_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_ab
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/gate_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "clean_ab GPU gate (job $SLURM_JOB_ID) ended rc=$rc on $(hostname)
$(grep -E "\[gate\] .*(PASS|FAIL)$|ms/model-epoch" $LOG | sed "s/  */ /g" | cut -c1-230 | head -16)
$([ $rc -eq 0 ] || tail -n 3 $LOG)"' EXIT
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
.venv/bin/python -c "import jax; assert jax.default_backend() == 'gpu', jax.devices()"
PY=".venv/bin/python $D/train_ab.py"
$PY --arm nfw --gate --n-list 50 --chunks 0
for arm in mw22 mw22m12i mw22fit; do $PY --arm $arm --gate --n-list 2000,50 --chunks 0; done
