#!/usr/bin/env bash
# Experiment A on the team's Brev instance. Instructions: README.md in this folder.
#
#   bash run_on_brev.sh setup <folder of Pan's repo>   once: own copy of the repo, data, models
#   bash run_on_brev.sh check                          2-minute trial run
#   bash run_on_brev.sh train                          real training in the background
#   bash run_on_brev.sh status                         progress, time left, checkpoints
#   bash run_on_brev.sh resume                         continue after an interruption
#   bash run_on_brev.sh stop                           stop the job that this script started
#   bash run_on_brev.sh test <model> <scene> <N>       simulator test in the background
#        model: aux | aux:<step> | mlock | <folder>     scene: layoutc | official | default | wide
#   bash run_on_brev.sh results                        success counts of all tests
#   bash run_on_brev.sh pack                           one file with everything worth keeping
#
# Pan's folder is only read (its installed Python environments are reused). All files go to $WORK.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${EXPA_WORK:-$HOME/expA}"
REPO="$WORK/repo"
DATA="$WORK/data/G10_toy_mw_v2"
OUT="$WORK/train"
LOGS="$WORK/logs"
CONF="$WORK/pan_repo.txt"

STEPS=60000         # Ethan's recipe saves every 20K, so 60K has a direct baseline
MAX_HOURS=9.75      # training saves and stops by itself after this time
SAVE_FREQ=5000
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}}'

die() { echo "ERROR: $*" >&2; exit 1; }
pan() { [ -f "$WORK/setup.ok" ] || die "setup has not completed; run it first"; cat "$CONF"; }

running() {  # true if the job started by this script is alive
    [ -f "$WORK/job.pid" ] && kill -0 "$(cat "$WORK/job.pid")" 2>/dev/null
}

need_free_gpu() {
    running && die "a job of this script is still running (see: status)"
    local used; used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
    [ "$used" -lt 1500 ] || die "the GPU is in use (${used} MiB). Is Pan still running something? Ask first."
}

background() {  # background <log> <command...>: survives closing the terminal
    local log="$1"; shift
    setsid nohup "$@" >"$log" 2>&1 </dev/null &
    echo $! >"$WORK/job.pid"; echo "$log" >"$WORK/job.log"
    echo "Started in the background. Log: $log"
}

train_args() {  # train_args <output folder> <steps> <save every> <log every>
    ARGS=(--dataset.repo_id=ethan0912/G10_toy_mw_v2 --dataset.root="$DATA"
        --policy.type=act --policy.device=cuda --policy.push_to_hub=false
        --policy.chunk_size=50 --policy.n_action_steps=50
        --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5
        --batch_size=32 --num_workers=8 --seed=1000 --wandb.enable=false
        --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2
        "--dataset.image_transforms.tfs=$TFS"
        --output_dir="$1" --job_name=act_aux_pos --steps="$2" --save_freq="$3" --log_freq="$4")
}

cmd="${1:-help}"; shift || true
case "$cmd" in
setup)
    P="$(cd "${1:?give the folder of Pan\'s repo}" && pwd)"
    [ -x "$P/.venv/bin/python" ] || die "no training environment at $P/.venv"
    [ -x "$P/.venv-sim/bin/python" ] || die "no simulator environment at $P/.venv-sim"
    mkdir -p "$WORK/data" "$WORK/models" "$LOGS"; echo "$P" >"$CONF"
    free="$(df --output=avail -BG "$WORK" | tail -1 | tr -dc 0-9)"
    [ "$free" -ge 25 ] || die "only ${free} GB free; this needs about 25 GB"
    if [ ! -d "$REPO/.git" ]; then
        git clone -q https://github.com/godfathern/physical-ai26-course-project.git "$REPO"
        # Pan's fix: every model sees the same scenes in the wide and held-out-light tests.
        git -C "$REPO" -c user.name=expA -c user.email=expA@localhost \
            merge -q --no-edit origin/review/g10-wide-layout-diag
    fi
    "$P/.venv/bin/hf" download ethan0912/G10_toy_mw_v2 --repo-type dataset --local-dir "$DATA" >/dev/null
    "$P/.venv/bin/hf" download ethan0912/G10_act_toy_mw2_B_s2000_c160 --local-dir "$WORK/models/mlock" >/dev/null
    "$P/.venv/bin/python" - "$DATA" <<'PY'
import json, sys
import torchvision
i = json.load(open(sys.argv[1] + "/meta/info.json"))
assert (i["total_episodes"], i["total_frames"]) == (299, 725075), i
torchvision.models.resnet18(weights="IMAGENET1K_V1")
print("dataset complete: 299 demos, 725,075 frames")
PY
    touch "$WORK/setup.ok"
    echo "Setup done. Next: bash run_on_brev.sh check"
    ;;
check)
    need_free_gpu
    P="$(pan)"
    T="$(mktemp -d "$WORK/check.XXXX")"
    train_args "$T/run" 60 60 20
    sed 's/^LOG_EVERY = 200/LOG_EVERY = 20/' "$HERE/train_aux_pos.py" >"$T/train_aux_pos.py"
    "$P/.venv/bin/python" "$T/train_aux_pos.py" --aux_weight 0.1 "${ARGS[@]}" >"$T/log.txt" 2>&1 \
        || { tail -25 "$T/log.txt"; die "trial run failed, full log: $T/log.txt"; }
    grep -oE '\[aux\].*' "$T/log.txt"
    tr '\r' '\n' <"$T/log.txt" | grep -oE 'updt_s:[0-9.]+ data_s:[0-9.]+' | tail -1 | python3 -c "
import re, sys
u, d = map(float, re.findall(r'[0-9.]+', sys.stdin.read()))
h = ($STEPS * (u + d)) / 3600
print(f'Speed: {1 / (u + d):.2f} steps/s. $STEPS steps would take {h:.1f} h (limit: $MAX_HOURS h).')
if h > $MAX_HOURS: print(f'It will stop by itself near step {int($MAX_HOURS * 3600 / (u + d)):,}.')"
    test -f "$T/run/checkpoints/last/pretrained_model/model.safetensors" && echo "Checkpoint saved correctly."
    rm -rf "$T"
    echo "Check passed. Next: bash run_on_brev.sh train"
    ;;
train)
    need_free_gpu
    [ ! -e "$OUT" ] || die "$OUT already exists. Use 'resume', or rename that folder first."
    P="$(pan)"; train_args "$OUT" "$STEPS" "$SAVE_FREQ" 200; date +%s >"$WORK/train.start"
    background "$LOGS/train.log" "$P/.venv/bin/python" "$HERE/train_aux_pos.py" \
        --aux_weight 0.1 --max_hours "$MAX_HOURS" "${ARGS[@]}"
    ;;
resume)
    need_free_gpu
    P="$(pan)"; C="$OUT/checkpoints/last/pretrained_model/train_config.json"
    [ -f "$C" ] || die "no checkpoint to continue from"
    left="$(python3 -c "import time; print(round($MAX_HOURS - (time.time() - $(cat "$WORK/train.start")) / 3600, 2))")"
    python3 -c "import sys; sys.exit(0 if $left > 0.2 else 1)" || die "the $MAX_HOURS h since the first start are used up"
    echo "$left h left"
    background "$LOGS/train_resumed_$(date +%H%M).log" "$P/.venv/bin/python" "$HERE/train_aux_pos.py" \
        --aux_weight 0.1 --max_hours "$left" --config_path="$C" --resume=true
    ;;
status)
    if running; then echo "RUNNING"; else echo "NOT RUNNING"; fi
    L="$(cat "$WORK/job.log" 2>/dev/null)" || die "nothing started yet"
    echo "Log: $L"
    tr '\r' '\n' <"$L" | grep -oE '\[aux\].*|\[Evaluation\].*|Training: .*step/s\]|[A-Za-z]*Error.*' | tail -4 || true
    [ ! -d "$OUT/checkpoints" ] || echo "Checkpoints: $(ls "$OUT/checkpoints" | tr '\n' ' ')"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    ;;
stop)
    running || die "no job of this script is running"
    kill -TERM -- "-$(cat "$WORK/job.pid")"; echo "Stopped. Saved checkpoints are kept."
    ;;
test)
    model="${1:?model}"; scene="${2:?scene}"; n="${3:?number of episodes}"
    need_free_gpu
    case "$model" in
        aux) M="$(readlink -f "$OUT/checkpoints/last")/pretrained_model" ;;
        aux:*) M="$OUT/checkpoints/$(printf %06d "${model#aux:}")/pretrained_model" ;;
        mlock) M="$WORK/models/mlock" ;;
        *) M="$(cd "$model" && pwd)" ;;
    esac
    [ -f "$M/model.safetensors" ] || die "no model at $M"
    echo "Model: $M"
    case "$scene" in  # seeds as in the team's own tests
        layoutc) TASK=diag/toy_blocks_heldout_pose_eval.py; SEED=42 ;;
        official) TASK=eval/toy_blocks_collection_eval.py; SEED=42 ;;
        default) TASK=diag/toy_blocks_defaultpos_eval.py; SEED=42 ;;
        wide) TASK=diag/toy_blocks_devwide_eval.py; SEED=8000 ;;
        *) die "scene must be layoutc, official, default or wide" ;;
    esac
    P="$(pan)"; name="${model//[^a-zA-Z0-9]/_}_${scene}_$(date +%d%H%M)"
    cat >"$WORK/test_job.sh" <<SH
export SIM_VENV="$P/.venv-sim"
source "$REPO/scripts/sim_env.sh"
export PYTHONPATH="$REPO/packages/simulator/src:\${PYTHONPATH:-}"
unset DISPLAY
cd "$REPO"
exec python scripts/rollout.py --task="$TASK" --policy_type=lerobot-act --policy_checkpoint_path="$M" \\
    --device=cuda --enable_cameras --headless --eval_rounds=$n --seed=$SEED --save_video "$WORK/videos/$name"
SH
    background "$LOGS/test_$name.log" bash "$WORK/test_job.sh"
    ;;
results)
    shopt -s nullglob
    for f in "$LOGS"/test_*.log; do
        echo "$(basename "$f" .log): $(grep -oE '\[[0-9]+/[0-9]+\]' "$f" | tail -1 || true)"
    done
    ;;
pack)
    shopt -s nullglob
    F="$WORK/expA_results.tar.gz"; cd "$WORK"
    items=(logs)
    [ ! -d videos ] || items+=(videos)
    [ ! -d repo/outputs/rollout ] || items+=(repo/outputs/rollout)
    last="$(readlink -f "$OUT/checkpoints/last" 2>/dev/null || true)"  # newest complete checkpoint
    for s in $(printf '%s\n' "$(basename "${last:-none}")" 020000 040000 060000 | sort -u); do
        s="train/checkpoints/$s"
        [ ! -f "$s/aux_head.safetensors" ] || items+=("$s/pretrained_model" "$s/aux_head.safetensors")
    done
    tar czf "$F" "${items[@]}"
    ls -lh "$F"
    ;;
*) sed -n '2,18p' "${BASH_SOURCE[0]}" ;;
esac
