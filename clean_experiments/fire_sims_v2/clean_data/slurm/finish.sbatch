#!/usr/bin/env bash
# Runs after the training array (afterany): writes results/summary.md (per-n medians),
# renders every figure to figs/ (plots.py) and posts the summary, the array's final
# states, the shard coverage and the headline PNGs to Discord.
#SBATCH --job-name=cd_finish
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=clean_experiments/fire_sims_v2/clean_data/logs/finish_%j.log
D=clean_experiments/fire_sims_v2/clean_data
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MPLBACKEND=Agg
states=$(sacct -X -n -j "$WATCH" -o State%20 | sort | uniq -c | tr -s ' ' | tr '\n' ';')
nsh=$(ls $D/results/shards/*.npz 2>/dev/null | grep -vc tmp)
.venv/bin/python $D/summarize.py > $D/logs/summary_${SLURM_JOB_ID}.txt 2>&1
.venv/bin/python $D/plots.py > $D/logs/plots_${SLURM_JOB_ID}.txt 2>&1
$NOTIFY "clean_data training (job $WATCH) finished: states:$states shards $nsh/110
$(head -c 1500 $D/logs/summary_${SLURM_JOB_ID}.txt)"
URL=$(cat ~/.galacto_webhook)
files=()
i=0
for f in error_vs_n rotation_curve density_vs_R convergence; do
    [ -f $D/figs/clean_$f.png ] && files+=(-F "files[$i]=@$D/figs/clean_$f.png") && i=$((i + 1))
done
[ $i -gt 0 ] && curl -s -o /dev/null -w "discord HTTP %{http_code}\n" \
    --form-string 'payload_json={"content":"clean_data figures (figs/clean_*.pdf)"}' "${files[@]}" "$URL"
