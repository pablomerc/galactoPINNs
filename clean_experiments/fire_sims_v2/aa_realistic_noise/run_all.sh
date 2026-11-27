#!/usr/bin/env bash
# One launcher for the realistic-noise recovery run (PLAN.md). From the galactoPINNs repo root:
#
#   bash clean_experiments/fire_sims_v2/aa_realistic_noise/run_all.sh all     smoke -> gate -> train -> finish
#   bash clean_experiments/fire_sims_v2/aa_realistic_noise/run_all.sh status  shards, gate verdicts, queue
#   bash clean_experiments/fire_sims_v2/aa_realistic_noise/run_all.sh smoke   CPU smoke (toy gates, smoke/ only)
#   bash clean_experiments/fire_sims_v2/aa_realistic_noise/run_all.sh gate    GPU gates + the 2 chunk-0 shards
#   bash clean_experiments/fire_sims_v2/aa_realistic_noise/run_all.sh train   (re)submit only the array tasks
#                                                                             that still have missing shards
#   bash clean_experiments/fire_sims_v2/aa_realistic_noise/run_all.sh finish  summary + figures + Discord
#                                                                             (WATCH=<array>, default the last one)
# Stages whose outputs exist are skipped (smoke / gate: every gate JSON "ok": true and the
# shards they write; train: all 110 shards), a stage whose job is already in the queue is
# waited for instead of resubmitted, and finished shards are never recomputed. Each stage
# waits for the previous one (afterok + --kill-on-invalid-dep, so a failed gate cancels the
# array; finish waits afterany). Every job reports to Discord, and so does every submission.
# Job ids are appended to aa_realistic_noise/logs/jobs.txt.
#
# Env overrides: GPU=l40s|h200 (default l40s), CONC=4 (array concurrency),
#                TRAIN_TIME=01:00:00, NGROUP=2 (array tasks per n), DEP=<jobid> (wait for it),
#                DRY=1 (print the sbatch commands instead; nothing is submitted, logged or posted).
set -euo pipefail
cd "$(dirname "$0")/../../.."                   # repo root
D=clean_experiments/fire_sims_v2/aa_realistic_noise
NOTIFY=clean_experiments/fire_sims_v2/engaging_run/notify.sh
PY=.venv/bin/python
GPU=${GPU:-l40s}; CONC=${CONC:-4}; TRAIN_TIME=${TRAIN_TIME:-01:00:00}; NGROUP=${NGROUP:-2}
CPU_ARGS=(-p mit_normal -A mit_amf_advanced_cpu -q mit_amf_advanced_cpu)
GPU_ARGS=(-p mit_normal_gpu -A mit_amf_advanced_gpu -q mit_amf_advanced_gpu --gres=gpu:$GPU:1)
N_LIST=(2000 1500 1000 750 500 300 200 150 100 75 50)   # = slurm/train.sbatch
MAX_SUBMIT=64                                           # MaxSubmitPU per partition
[ $((10 % NGROUP)) -eq 0 ] || { echo "NGROUP must divide 10 (got $NGROUP)"; exit 2; }
PER=$((10 / NGROUP))
# gate JSONs (results/gate/<name>.json) each stage writes; = slurm/smoke.sbatch, slurm/gate.sbatch
SMOKE_JSONS=(gate_data_n0050_c000-009 gate_loo_n0050_c000-001 gate_n0050_c000-000)
GATE_JSONS=(gate_data_n2000_c000-009 gate_data_n0050_c000-009 gate_loo_n0050_c000-009
            gate_n2000_c000-009 gate_n0050_c000-009)
SUBMITTED=()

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

# one line per gate JSON: PASS / FAIL [first failed checks] / missing, plus the timing of the
# vs-single gate ((d): peak memory and the projected array-task time for PER chunks)
verdicts() {             # verdicts <gate dir> <name>...
    PER=$PER $PY - "$@" <<'PY'
import json, os, sys
from pathlib import Path
d, per = Path(sys.argv[1]), int(os.environ["PER"])
for name in sys.argv[2:]:
    f = d / f"{name}.json"
    try:
        r = json.loads(f.read_text())
    except FileNotFoundError:
        print(f"  {name:26s} missing"); continue
    except ValueError:
        print(f"  {name:26s} unreadable"); continue
    bad = [c["name"].strip() for c in r.get("checks", []) if not c.get("ok")]
    line = f"  {name:26s} " + ("PASS" if r.get("ok") is True else f"FAIL {bad[:3]}")
    if "ms_per_model_epoch" in r:
        task = per * (r["seconds_train"] + r["seconds_data"]) / 60
        line += (f"  ({r['ms_per_model_epoch']:.3f} ms/model-epoch, peak {r['peak_gib']:.1f} GiB,"
                 f" {r['device']}; {per}-chunk task ~{task:.0f} min)")
    print(line)
PY
}
all_ok() {               # every named JSON PASSes (a python failure counts as not ok)
    [ "$(verdicts "$@" | grep -cE '^  [^ ]+ +PASS')" -eq $(($# - 1)) ]; }

# id of a queued / running job with this name (an array prints its array job id)
queued() { { squeue -h -u "$USER" -n "$1" -o %F 2>/dev/null || true; } | sort -u | head -n 1; }

dep() { [ -n "${1:-}" ] && echo "--dependency=afterok:$1 --kill-on-invalid-dep=yes" || true; }
sb() {                   # sbatch, or with DRY=1 print it and return a fake id
    if [ -z "${DRY:-}" ]; then sbatch "$@"; return; fi
    echo "  [dry] sbatch $*" >&2; echo "dry_$(basename "${@: -1}" .sbatch)"; }
log_job() {
    [ -n "${DRY:-}" ] && return
    echo "$1=$2 ($(date '+%F %T'))" >> $D/logs/jobs.txt; SUBMITTED+=("$1 $2${3:+ ($3)}"); }

submit_smoke() {
    if all_ok $D/smoke/results/gate "${SMOKE_JSONS[@]}" && [ -f $D/smoke/results/shards/n0050_c000-000.npz ]; then
        echo "smoke: done"; return; fi
    local j; j=$(queued rn_smoke)
    if [ -n "$j" ]; then echo "smoke: job $j already queued"; DEP=$j; return; fi
    j=$(sb --parsable "${CPU_ARGS[@]}" $(dep "${DEP:-}") $D/slurm/smoke.sbatch)
    log_job smoke "$j" "CPU${DEP:+, afterok:$DEP}"; echo "smoke: job $j"; DEP=$j
}

gate_done() { all_ok $D/results/gate "${GATE_JSONS[@]}" && [ -f "$(shard 2000 0)" ] && [ -f "$(shard 50 0)" ]; }

submit_gate() {
    if gate_done; then echo "gate: done"; return; fi
    local j; j=$(queued rn_gate)
    if [ -n "$j" ]; then echo "gate: job $j already queued"; DEP=$j; return; fi
    j=$(sb --parsable "${GPU_ARGS[@]}" $(dep "${DEP:-}") $D/slurm/gate.sbatch)
    log_job gate "$j" "$GPU${DEP:+, afterok:$DEP}"; echo "gate: job $j"; DEP=$j
}

submit_train() {
    local q; q=$(queued rn_train)
    if [ -n "$q" ]; then echo "train: array $q already queued (not resubmitting)"; return; fi
    if [ -z "${DEP:-}" ] && ! gate_done; then             # never train before the gates pass
        DEP=$(queued rn_gate)
        if [ -z "$DEP" ]; then echo "train: the GPU gate has not passed; run '$0 gate' first" >&2; return; fi
        echo "train: waiting for the queued gate job $DEP"
    fi
    local ids; ids=$(missing_tasks)
    if [ -z "$ids" ]; then echo "train: all shards present"; return; fi
    local n_ids n_gpu; n_ids=$(echo "$ids" | tr ',' '\n' | wc -l)
    n_gpu=$({ squeue -h -r -u "$USER" -p mit_normal_gpu 2>/dev/null || true; } | wc -l)
    if [ $((n_ids + n_gpu)) -gt $MAX_SUBMIT ]; then
        echo "train: NOT submitted: $n_ids tasks + $n_gpu queued GPU jobs > MaxSubmitPU $MAX_SUBMIT" >&2
        return; fi
    local j; j=$(sb --parsable "${GPU_ARGS[@]}" -t "$TRAIN_TIME" --array="$ids%$CONC" \
                 --export=ALL,NGROUP=$NGROUP $(dep "${DEP:-}") $D/slurm/train.sbatch)
    log_job train "$j" "tasks $ids %$CONC on $GPU${DEP:+, afterok:$DEP}"; echo "train: array $j, tasks $ids"
    DEP=$j submit_finish "$j"
}

submit_finish() {        # $1 = the array to report on (default: the last train array in jobs.txt)
    local w=${1:-${WATCH:-$(sed -n 's/^train=\([0-9]*\).*/\1/p' $D/logs/jobs.txt | tail -n 1)}}
    local d=(); [ -n "${DEP:-}" ] && d=(--dependency=afterany:$DEP)
    local f; f=$(sb --parsable "${CPU_ARGS[@]}" "${d[@]}" --export=ALL,WATCH=$w $D/slurm/finish.sbatch)
    log_job finish "$f" "${DEP:+afterany:$DEP}"; echo "finish: job $f${DEP:+ (afterany:$DEP)}, watching ${w:-nothing}"
}

status() {
    echo "smoke gates (smoke/results/gate):"; verdicts $D/smoke/results/gate "${SMOKE_JSONS[@]}"
    echo "GPU gates (results/gate):";         verdicts $D/results/gate "${GATE_JSONS[@]}"
    local n ch have tot=0
    for n in "${N_LIST[@]}"; do
        have=0; for ((ch = 0; ch < 10; ch++)); do [ -f "$(shard "$n" "$ch")" ] && have=$((have + 1)); done
        printf "n=%-5s %2d/10 shards\n" "$n" "$have"; tot=$((tot + have))
    done
    echo "total: $tot/110 shards"
    echo "array tasks still needed (NGROUP=$NGROUP): $(missing_tasks)"
    squeue -u "$USER" -o "%.18i %.12j %.9T %.10M %R" | grep -E "JOBID|rn_" || true
}

case "${1:-status}" in
    status) status ;;
    smoke)  submit_smoke ;;
    gate)   submit_gate ;;
    train)  submit_train ;;
    finish) submit_finish ;;
    all)    submit_smoke; submit_gate; submit_train ;;
    *) echo "usage: $0 {status|smoke|gate|train|finish|all}"; exit 2 ;;
esac
if [ ${#SUBMITTED[@]} -gt 0 ]; then
    $NOTIFY "realistic_noise: submitted $(IFS=';'; echo "${SUBMITTED[*]}")" || true
fi
