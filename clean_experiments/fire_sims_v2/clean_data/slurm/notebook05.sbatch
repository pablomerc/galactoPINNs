#!/usr/bin/env bash
# Regenerates and executes notebook 05 (every line-of-sight figure, clean and realistic noise). CPU only.
# The galactopinns kernel pins itself to CPUs 0-7 (taskset, a login-node fix) that a job's cpuset may not
# hold, so this job runs the same python through a job-local kernel spec without the pinning.
# From the galactoPINNs repo root:
#   sbatch -p pg_mki_aryeh clean_experiments/fire_sims_v2/clean_data/slurm/notebook05.sbatch
#SBATCH --job-name=cd_nb05
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/nb05_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2/clean_data
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
LOG=$D/logs/nb05_${SLURM_JOB_ID}.log
trap 'rc=$?; $NOTIFY "notebook 05 (job $SLURM_JOB_ID) ended rc=$rc
$(grep -E "Error|Traceback|wrote|Writing" $LOG | tail -6)"' EXIT
export JAX_PLATFORMS=cpu MPLBACKEND=Agg OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
K=${TMPDIR:-/tmp}/nb05_$SLURM_JOB_ID/kernels/galactopinns_job
mkdir -p "$K"
cat > "$K/kernel.json" <<JSON
{"argv": ["/home/pablomer/venvs/galactopinns/bin/python", "-Xfrozen_modules=off", "-m", "ipykernel_launcher",
          "-f", "{connection_file}"], "display_name": "galactopinns (job)", "language": "python"}
JSON
export JUPYTER_PATH=${TMPDIR:-/tmp}/nb05_$SLURM_JOB_ID
echo "host $(hostname) cpus $SLURM_CPUS_PER_TASK"
(   # subshell: the EXIT trap's relative paths need the repo root as cwd
    cd $D
    ../../../.venv/bin/python make_notebooks.py 05_lines_of_sight.ipynb
    time ~/miniforge3/envs/torchenv/bin/jupyter-nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=galactopinns_job --ExecutePreprocessor.timeout=1800 05_lines_of_sight.ipynb
)
ls -l $D/../aa_realistic_noise/figs | grep -E "noisy_los|losm7"
