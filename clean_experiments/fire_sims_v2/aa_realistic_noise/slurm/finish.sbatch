#!/usr/bin/env bash
# Runs after the training array (afterany): writes results/summary.md (summarize.py), renders
# the figures to figs/ (plots.py; both work on partial results) and posts the array's final
# states, the shard coverage, the head of the summary and the headline PNGs to Discord.
# WATCH = the array job id (set by run_all.sh; empty = no array to report on).
#SBATCH --job-name=rn_finish
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=clean_experiments/fire_sims_v2/aa_realistic_noise/logs/finish_%j.log
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MPLBACKEND=Agg
states="n/a"
[ -n "${WATCH:-}" ] && states=$(sacct -X -n -j "$WATCH" -o State%20 | sort | uniq -c | tr -s ' ' | tr '\n' ';')
nsh=$(ls $D/results/shards/*.npz 2>/dev/null | grep -vc tmp)
SUM_LOG=$D/logs/summary_${SLURM_JOB_ID}.txt
PLOT_LOG=$D/logs/plots_${SLURM_JOB_ID}.txt
.venv/bin/python $D/summarize.py > $SUM_LOG 2>&1; rs=$?
.venv/bin/python $D/plots.py > $PLOT_LOG 2>&1; rp=$?
# the summary itself if summarize.py succeeded, else its traceback
SUM=$D/results/summary.md
{ [ $rs -eq 0 ] && [ -f $SUM ]; } || SUM=$SUM_LOG
$NOTIFY "realistic_noise training (job ${WATCH:-none}) finished: states:$states shards $nsh/110 | summarize rc=$rs plots rc=$rp
$([ $rp -eq 0 ] || tail -n 3 $PLOT_LOG)
$(head -c 1400 $SUM)"
URL=$(cat ~/.galacto_webhook)
files=()
i=0
for f in noisy_error_vs_n noisy_cost_of_noise baryon_budget chi_stop_stats; do
    [ -f $D/figs/$f.png ] && files+=(-F "files[$i]=@$D/figs/$f.png") && i=$((i + 1))
done
[ $i -gt 0 ] && curl -s -o /dev/null -w "discord HTTP %{http_code}\n" \
    --form-string 'payload_json={"content":"realistic_noise figures (aa_realistic_noise/figs/*.pdf)"}' "${files[@]}" "$URL"
echo "finish: done (summarize rc=$rs, plots rc=$rp)"
