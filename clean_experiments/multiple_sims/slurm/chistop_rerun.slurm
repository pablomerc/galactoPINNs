#!/bin/bash
# Chi-matched-stopping rerun of PINN IV, one sim per job — fit stages only
# (truth/BFE caches from the original pipeline are reused; results go to
# results/<sim>/{nfw,bfe}-chistop/, legacy dirs untouched).
# Submit as:  sbatch -J gpchi_<sim> --export=ALL,SIM=<sim> chistop_rerun.slurm
#SBATCH -p ou_mki,mit_normal
#SBATCH -C rocky8
#SBATCH -t 03:00:00
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -o /home/pablomer/orcd/pool/galactoPINNs/clean_experiments/multiple_sims/logs/%x_%j.out

# no `set -u`: Engaging's bashrc/conda blocks blow up under nounset
set -eo pipefail

SIM=${SIM:?submit with --export=ALL,SIM=m12x}
MS=/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/multiple_sims
PY=$HOME/venvs/galactopinns/bin/python

export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

note() { "$PY" "$MS/notify.py" "$1" || true; }
trap 'note "❌ [$SIM] chistop job $SLURM_JOB_ID FAILED at stage ${STAGE:-startup} — see logs/gpchi_${SIM}_${SLURM_JOB_ID}.out"' ERR

cd "$MS"
note "🚀 [$SIM] chistop rerun started (job $SLURM_JOB_ID)"

STAGE=fit-nfw-chi;  $PY run_multi.py --sim "$SIM" --baseline nfw --stop chi
STAGE=fit-bfe-chi;  $PY run_multi.py --sim "$SIM" --baseline bfe --stop chi

note "✅ [$SIM] chistop rerun done (job $SLURM_JOB_ID)"
