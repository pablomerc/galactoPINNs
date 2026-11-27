#!/usr/bin/env bash
# Submits the tail of the 70-task grid once the head array has drained a bit:
# mit_normal_gpu's partition QOS caps queued+running jobs per user at 64
# (MaxSubmitPU; the premium QOS does not override it) and every array task counts.
# usage: HEAD=<head array jobid> REST=<task ids> sbatch --dependency=afterany:<head>_<k> submit_rest.sbatch
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=clean_experiments/fire_sims_v2/logs/submit_rest_%j.log
set -eo pipefail
D=clean_experiments/fire_sims_v2
GPU="-p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:l40s:1"
JB=$(FOLD_CHUNK=0 sbatch --parsable --array=$REST%4 $GPU -t 00:20:00 $D/slurm/loo_vs_chi.sbatch)
JN=$(WATCH="$HEAD,$JB" TAG="step 4 grid (69 tasks, L40S)" sbatch --parsable -J loo_notify \
     -p mit_normal -A mit_amf_advanced_cpu -q mit_amf_advanced_cpu \
     --dependency=afterany:$HEAD:$JB $D/engaging_run/notify_after.sbatch)
echo "tail array $JB ($REST)  final notify $JN" | tee -a $D/engaging_run/jobs.txt
$D/engaging_run/notify.sh "loo_vs_chi: grid tail submitted (tasks $REST): job $JB; final notify job $JN"
