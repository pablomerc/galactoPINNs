#!/usr/bin/env bash
# Runs after the sweep array (afterany): counts outputs, collects gate lines, pings Discord.
#SBATCH --job-name=tt_sweep_fin
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=tensor/stage1/logs/sweep_finish_%j.log
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
NOUT=$(ls tensor/stage1/sweep/*.npz 2>/dev/null | wc -l)
NFAIL=$(grep -h "^\[FAIL\]\|^\[gate\] FAILED" tensor/stage1/logs/sweep_${WATCH}_*.log 2>/dev/null | wc -l)
NBAD=$(sacct -j $WATCH -n -X -o State | grep -vc COMPLETED)
WORST=$(grep -h "^\[ok\]" tensor/stage1/logs/sweep_${WATCH}_*.log | sed -E "s/.*flux_rel': ([0-9.e+-]+).*hess_jac_rel': ([0-9.e+-]+).*/\1 \2/" | sort -g -k1 | tail -1)
$NOTIFY "[tensor] Stage-1B sweep (array $WATCH) finished: $NOUT output files (expect 336 = 330 + 5 long + NFW), $NFAIL gate failures, $NBAD tasks not COMPLETED; worst gates (flux_rel hess_jac_rel) = $WORST"
