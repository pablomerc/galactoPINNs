#!/usr/bin/env bash
# One launcher for the clean-data recovery run (PLAN.md). From the galactoPINNs repo root:
#
#   bash clean_experiments/fire_sims_v2/clean_data/run_all.sh all      inputs -> gate -> train -> finish
#   bash clean_experiments/fire_sims_v2/clean_data/run_all.sh status   what exists / what is missing
#   bash clean_experiments/fire_sims_v2/clean_data/run_all.sh train    (re)submit only the array tasks
#                                                                      that still have missing shards
# Stages whose outputs exist are skipped, finished shards are never recomputed, and
# each stage waits for the previous one (afterok; finish waits afterany). Every job
# reports to Discord. Job ids are appended to clean_data/logs/jobs.txt.
#
# Env overrides: GPU=l40s|h200 (default l40s), CONC=4 (array concurrency),
#                TRAIN_TIME=03:00:00, NGROUP=2 (array tasks per n), DEP=<jobid> (wait for it).
set -euo pipefail
cd "$(dirname "$0")/../../.."                   # repo root
D=clean_experiments/fire_sims_v2/clean_data
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
GPU=${GPU:-l40s}; CONC=${CONC:-4}; TRAIN_TIME=${TRAIN_TIME:-03:00:00}; NGROUP=${NGROUP:-2}
CPU_ARGS=(-p mit_normal -A mit_amf_advanced_cpu -q mit_amf_advanced_cpu)
GPU_ARGS=(-p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:$GPU:1)
N_LIST=(2000 1500 1000 750 500 300 200 150 100 75 50)   # = slurm/train.sbatch
PER=$((10 / NGROUP))

shard() { printf "%s/results/shards/n%04d_c%03d-%03d.npz" "$D" "$1" "$(($2 * 10))" "$(($2 * 10 + 9))"; }

missing_tasks() {        # array ids with at least one missing shard
    local ids=() id n g ch
    for ((id = 0; id < ${#N_LIST[@]} * NGROUP; id++)); do
        n=${N_LIST[$((id / NGROUP))]}; g=$((id % NGROUP))
        for ((ch = g * PER; ch < (g + 1) * PER; ch++)); do
            if [ ! -f "$(shard "$n" "$ch")" ]; then ids+=("$id"); break; fi
        done
    done
    local IFS=,; echo "${ids[*]}"
}

dep() { [ -n "${1:-}" ] && echo "--dependency=afterok:$1" || true; }
log_job() { echo "$1=$2 ($(date '+%F %T'))" >> $D/logs/jobs.txt; }

submit_inputs() {
    if [ -f $D/inputs/truth_extra.npz ]; then echo "inputs: done"; return; fi
    local j; j=$(sbatch --parsable "${CPU_ARGS[@]}" $(dep "${DEP:-}") $D/slurm/inputs.sbatch)
    log_job inputs "$j"; echo "inputs: job $j"; DEP=$j
}

submit_gate() {
    if [ -f $D/results/nfw_alone.npz ] && [ -f "$(shard 2000 0)" ] && [ -f "$(shard 50 0)" ]; then
        echo "gate: done"; return; fi
    local j; j=$(sbatch --parsable "${GPU_ARGS[@]}" $(dep "${DEP:-}") $D/slurm/gate.sbatch)
    log_job gate "$j"; echo "gate: job $j"; DEP=$j
}

submit_train() {
    local ids; ids=$(missing_tasks)
    if [ -z "$ids" ]; then echo "train: all shards present"; return; fi
    local j; j=$(sbatch --parsable "${GPU_ARGS[@]}" -t "$TRAIN_TIME" --array="$ids%$CONC" \
                 --export=ALL,NGROUP=$NGROUP $(dep "${DEP:-}") $D/slurm/train.sbatch)
    log_job train "$j"; echo "train: array $j, tasks $ids"
    local f; f=$(sbatch --parsable "${CPU_ARGS[@]}" --dependency=afterany:$j \
                 --export=ALL,WATCH=$j $D/slurm/finish.sbatch)
    log_job finish "$f"; echo "finish: job $f (afterany:$j)"
    $NOTIFY "clean_data: submitted training array $j (tasks $ids, %$CONC on $GPU) + finish job $f" || true
}

status() {
    echo "inputs:     pool_count_t100 $([ -f $D/inputs/pool_count_t100.npz ] && echo yes || echo no)," \
         "truth_extra $([ -f $D/inputs/truth_extra.npz ] && echo yes || echo no)"
    echo "nfw_alone:  $([ -f $D/results/nfw_alone.npz ] && echo yes || echo no)"
    local n ch have
    for n in "${N_LIST[@]}"; do
        have=0; for ((ch = 0; ch < 10; ch++)); do [ -f "$(shard "$n" "$ch")" ] && have=$((have + 1)); done
        printf "n=%-5s %2d/10 shards\n" "$n" "$have"
    done
    echo "array tasks still needed: $(missing_tasks)"
    squeue -u "$USER" -o "%.14i %.12j %.9T %.10M %R" | grep -E "JOBID|cd_" || true
}

case "${1:-status}" in
    status) status ;;
    inputs) submit_inputs ;;
    gate)   submit_gate ;;
    train)  submit_train ;;
    all)    submit_inputs; submit_gate; submit_train ;;
    *) echo "usage: $0 {status|inputs|gate|train|all}"; exit 2 ;;
esac
