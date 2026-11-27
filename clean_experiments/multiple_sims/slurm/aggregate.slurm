#!/bin/bash
# Aggregate all (sim, baseline) results into the two tables and post them to
# Discord. Submitted with --dependency=afterany:<all sim jobs> so it runs
# even if a sim failed (make_tables reports which runs are missing).
#SBATCH -J gp_tables
#SBATCH -p ou_mki,mit_normal
#SBATCH -C rocky8
#SBATCH -t 00:30:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o /home/pablomer/orcd/pool/galactoPINNs/clean_experiments/multiple_sims/logs/%x_%j.out

set -eo pipefail
MS=/home/pablomer/orcd/pool/galactoPINNs/clean_experiments/multiple_sims
PY=$HOME/venvs/galactopinns/bin/python
export JAX_PLATFORMS=cpu

cd "$MS"
$PY make_tables.py --notify
