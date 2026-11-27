#!/bin/bash
# Aggregate the chi-stop rerun into tables_chistop.md + tidy CSVs and post
# to Discord. Submit with --dependency=afterany:<all chistop sim jobs>.
#SBATCH -J gpchi_tables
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
$PY make_tables.py --tag chistop --notify
