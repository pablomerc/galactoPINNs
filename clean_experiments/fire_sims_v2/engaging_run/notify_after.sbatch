#!/usr/bin/env bash
# Tiny CPU job run with --dependency=afterany:<job>: pings Discord with the job's
# final states and the shard count. usage: WATCH=<jobid> TAG="text" sbatch ... notify_after.sbatch
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=clean_experiments/fire_sims_v2/logs/notify_%j.log
D=clean_experiments/fire_sims_v2
states=$(sacct -X -n -j "$WATCH" -o State%20 | sort | uniq -c | tr -s ' ' | tr '\n' ';')
nsh=$(ls $D/results/loo_vs_chi/results_loo_vs_chi/shards 2>/dev/null | wc -l)
$D/engaging_run/notify.sh "loo_vs_chi: $TAG (job $WATCH) finished — states:$states shards in results/loo_vs_chi/results_loo_vs_chi: $nsh/70"
