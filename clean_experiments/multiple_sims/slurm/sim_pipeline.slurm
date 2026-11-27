#!/bin/bash
# Per-sim pipeline: prepare -> build -> bfe -> PINN IV (nfw) -> PINN IV (bfe)
# Submit as:  sbatch -J gp_<sim> --export=ALL,SIM=<sim> sim_pipeline.slurm
# Every stage is idempotent, so a requeued/rerun job resumes where it died.
#SBATCH -p ou_mki,mit_normal
#SBATCH -C rocky8
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=180G
#SBATCH -o /home/pablomer/orcd/pool/galactoPINNs/clean_experiments/multiple_sims/logs/%x_%j.out

# no `set -u`: Engaging's bashrc/conda blocks blow up under nounset
set -eo pipefail

SIM=${SIM:?submit with --export=ALL,SIM=m12x}
MS=/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/multiple_sims
PY=$HOME/venvs/galactopinns/bin/python

export JAX_PLATFORMS=cpu
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

note() { "$PY" "$MS/notify.py" "$1" || true; }
trap 'note "❌ [$SIM] job $SLURM_JOB_ID FAILED at stage ${STAGE:-startup} — see logs/gp_${SIM}_${SLURM_JOB_ID}.out"' ERR

cd "$MS"
note "🚀 [$SIM] pipeline started (job $SLURM_JOB_ID, $SLURM_CPUS_PER_TASK cpus)"

STAGE=prepare;  $PY truth_multi.py --sim "$SIM" --stage prepare
STAGE=build;    $PY truth_multi.py --sim "$SIM" --stage build
STAGE=bfe;      $PY truth_multi.py --sim "$SIM" --stage bfe
note "🧮 [$SIM] truth + BFE built — training PINN IV (nfw, then bfe)"
STAGE=fit-nfw;  $PY run_multi.py --sim "$SIM" --baseline nfw
STAGE=fit-bfe;  $PY run_multi.py --sim "$SIM" --baseline bfe

note "✅ [$SIM] done (job $SLURM_JOB_ID)"
