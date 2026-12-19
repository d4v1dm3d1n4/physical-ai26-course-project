#!/bin/bash
# G10 12/17 review round 16 (三方結論_第十六輪.md). Codex + Gemini both agreed on:
#   c240  GPU2  resume B        (chunk 50, seed 1000) from its 160K training state to 240K
#   s2c240 GPU1 resume B_s2000  (chunk 50, seed 2000) from 160K to 240K
#   v3 x3 GPU4/8/9  train from scratch on toy_mw_v3 (= toy_mw_v2 + e-line wide + green-corner edge + WideExt
#                   f-line demos), same recipe as B (chunk 50, bs 32, lr 2e-5 for transformer and backbone,
#                   brightness/contrast jitter), seeds 1000/2000/3000, 240K steps, checkpoint every 20K so the
#                   160K checkpoint is available early for screening.
# Why resume instead of --policy.path: the three --policy.path fine-tunes of 12/16 (fresh AdamW) all failed the
# official layout (1/6, 1/6, 0/5) while both resumed runs passed (18/20, 19/20); until that is explained we only
# use resume (same data) or train from scratch (new data).
# Resume keeps the run's own optimizer state and config; only --steps is raised (ACT has no LR scheduler).
# The 160K checkpoints stay in checkpoints/160000. Artemis GPUs allowed for us: 1, 2, 4, 8, 9 only.
set -u
R=/mnt/train-data-5-hdd/ethan/poseidon_mirror/workspace/physical-ai26-course-project
cd $R
# 12/17 21:40: Artemis / filled up at 12:40 and the two c240 resumes hung (DataLoader could not create /tmp/pymp-*).
# Temporary files of new runs go to the HDD instead (round 17, Codex + Gemini agreed). Keep the path short:
# a long TMPDIR made DataLoader workers fail with "AF_UNIX path too long" (pubc, 12/17 22:11).
mkdir -p /mnt/train-data-5-hdd/ethan/tt  # short path: AF_UNIX socket paths must stay under 108 chars
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}}'
launch () { # $1 unit  $2 gpu  $3... command
  local u=$1 g=$2; shift 2
  systemctl --user reset-failed "$u" 2>/dev/null
  systemd-run --user --unit="$u" --working-directory=$R -p MemoryMax=16G -p Nice=5 \
    --setenv=CUDA_VISIBLE_DEVICES=$g --setenv=HF_USER=ethan_local --setenv=HOME=$HOME --setenv=NUMPY_MADVISE_HUGEPAGE=0 --setenv=TMPDIR=/mnt/train-data-5-hdd/ethan/tt --setenv=HF_DATASETS_CACHE=/mnt/train-data-5-hdd/ethan/hfds \
    --quiet /bin/bash -lc "exec > $R/logs/$u.log 2>&1; $*"
  echo "started $u on GPU $g"
}
case "${1:-resume}" in
resume)
  launch act_toy_mw2_B_c240 2 ".venv/bin/lerobot-train --config_path=outputs/train/act_toy_mw2_B/checkpoints/last/pretrained_model/train_config.json --resume=true --steps=240000"
  sleep 60
  launch act_toy_mw2_B_s2000_c240 1 ".venv/bin/lerobot-train --config_path=outputs/train/act_toy_mw2_B_s2000/checkpoints/last/pretrained_model/train_config.json --resume=true --steps=240000"
  ;;
v3)
  # wait for the merged dataset; Poseidon writes .READY only after the copy finished
  while [ ! -f datasets/ethan_local/toy_mw_v3/.READY ]; do sleep 60; done
  for pair in "1000 4" "2000 8" "3000 9"; do
    set -- $pair; S=$1; G=$2; N=act_toy_mw3_s$S
    launch $N $G ".venv/bin/lerobot-train --dataset.repo_id=ethan_local/toy_mw_v3 --dataset.root=datasets/ethan_local/toy_mw_v3 \
      --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
      --batch_size=32 --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
      --save_freq=20000 --log_freq=200 --num_workers=8 --wandb.enable=false --policy.type=act \
      --policy.chunk_size=50 --policy.n_action_steps=50 --seed=$S --steps=${STEPS:-240000} \
      --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$TFS'"
    sleep 60
  done
  ;;
esac
# ---- 16c (公開榜 100%, Codex + Gemini agreed): official-layout specialists, trained from scratch with B's recipe ----
#   pub_a  GPU1  toy_pub_a = toy_aligned_v1 (60) + toy_edge_d10_a (34, green far corner)              seed 1000
#   pub_b  GPU2  toy_pub_b = toy_pub_a + toy_wide_d10_b (54 wide, damping 10; covers the official area
#                with the +-2.5 cm pre-grasp offsets the aligned data lacks)                          seed 2000
# They start only after the 240K resumes on the same GPUs have finished. 120K steps, checkpoint every 20K.
# No new collection for round 1 (it would halve Poseidon's eval speed before the 12/18 lock).
# 12/17 15:10 user: "build the official-layout specialist now". GPUs 1/2 stay busy with the 240K resumes until ~23:00,
# so pub_a moves to GPU9 right away by stopping v3 seed 3000 (it was only ~8K steps in; two v3 seeds remain for the
# private-board pick). pub_b still waits for the resumes and then uses GPU2. Mode "pub" (both) is kept for reference.
if [ "${1:-}" = puba_now ]; then
  systemctl --user stop act_toy_mw3_s3000; sleep 20
  set -- a 1000 9; PUB_LIST="a 1000 9"
fi
if [ "${1:-}" = pubb_wait ]; then PUB_LIST="b 2000 2"; set -- pub; fi
if [ "${1:-}" = pub ] || [ -n "${PUB_LIST:-}" ]; then
  PUB_LIST=${PUB_LIST:-"a 1000 1;b 2000 2"}
  case "$PUB_LIST" in "a 1000 9") ;; *)
  while systemctl --user is-active -q act_toy_mw2_B_c240 || systemctl --user is-active -q act_toy_mw2_B_s2000_c240 \
        || [ ! -f datasets/ethan_local/toy_pub_a/.READY ] || [ ! -f datasets/ethan_local/toy_pub_b/.READY ]; do sleep 120; done
  ;; esac
  IFS=';' read -ra TRIOS <<< "$PUB_LIST"
  for trio in "${TRIOS[@]}"; do
    set -- $trio; D=toy_pub_$1; S=$2; G=$3; N=act_toy_pub$1_s$S
    launch $N $G ".venv/bin/lerobot-train --dataset.repo_id=ethan_local/$D --dataset.root=datasets/ethan_local/$D \
      --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
      --batch_size=32 --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
      --save_freq=20000 --log_freq=200 --num_workers=8 --wandb.enable=false --policy.type=act \
      --policy.chunk_size=50 --policy.n_action_steps=50 --seed=$S --steps=120000 \
      --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$TFS'"
    sleep 60
  done
fi

# ---- 12/17 evening: round 2 specialist (agreed fallback, moved earlier). 48 new EvalAligned-v0 attempts were collected
# on Poseidon (toy_aligned_d10_b, seed 140001). toy_pub_c = toy_aligned_v1 + toy_aligned_d10_b + toy_edge_d10_a, i.e.
# pub_a plus the new official-range demos. Same recipe, seed 3000, GPU1 once the B_s2000 240K resume has finished.
if [ "${1:-}" = pubc_wait ]; then
  while systemctl --user is-active -q act_toy_mw2_B_s2000_c240 || [ ! -f datasets/ethan_local/toy_pub_c/.READY ]; do sleep 120; done
  N=act_toy_pubc_s3000
  launch $N 1 ".venv/bin/lerobot-train --dataset.repo_id=ethan_local/toy_pub_c --dataset.root=datasets/ethan_local/toy_pub_c \
    --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
    --batch_size=32 --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --save_freq=20000 --log_freq=200 --num_workers=8 --wandb.enable=false --policy.type=act \
    --policy.chunk_size=50 --policy.n_action_steps=50 --seed=3000 --steps=120000 \
    --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$TFS'"
fi

# ---- 12/18 05:55: Artemis / dropped to 1.8 GB free (about -0.85 GB/h, other users). Runs started before the TMPDIR
# change still write DataLoader sockets to /tmp and would hang like the c240 resumes did on 12/17. Each such run is
# restarted with --resume from its newest checkpoint as soon as that checkpoint is written, so the new process
# gets the short HDD TMPDIR. Usage: resume_tmp <unit> <gpu> <wait_for_step (6-digit dir name) or now>
if [ "${1:-}" = resume_tmp ]; then
  U=$2; G=$3; W=$4; C=outputs/train/$U/checkpoints
  if [ "$W" != now ]; then
    until [ "$(readlink $C/last)" = "$W" ] && [ -f $C/$W/training_state/training_step.json ]; do sleep 30; done
    sleep 60   # let the checkpoint finish writing
  fi
  systemctl --user stop $U; sleep 20
  mv logs/$U.log logs/$U.pre_resume_$(date +%m%d_%H%M).log
  launch $U $G ".venv/bin/lerobot-train --config_path=$C/last/pretrained_model/train_config.json --resume=true"
fi

# ---- 12/18 08:40: GPU9 is free after puba finished; restart v3 seed 3000 (stopped on 12/17 at ~8K steps to make room
# for puba, so it had no checkpoint) from scratch with the same v3 recipe. Usage: v3one <seed> <gpu>
if [ "${1:-}" = v3one ]; then
  S=$2; G=$3; N=act_toy_mw3_s$S
  launch $N $G ".venv/bin/lerobot-train --dataset.repo_id=ethan_local/toy_mw_v3 --dataset.root=datasets/ethan_local/toy_mw_v3 \
    --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
    --batch_size=32 --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --save_freq=20000 --log_freq=200 --num_workers=8 --wandb.enable=false --policy.type=act \
    --policy.chunk_size=50 --policy.n_action_steps=50 --seed=$S --steps=${STEPS:-240000} \
    --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$TFS'"
fi
# 12/18 21:20: copy of _launch_r16_1217.sh; v3one now takes STEPS from the environment (default 240000).
# Seeds 6000/7000 run to 160K on GPUs 4/8 so both GPUs are free again for the v4 runs on 12/19 evening.

# ---- 12/18 23:40: v4 (round 17, Gemini compromise as chosen by the user): toy_mw_v4 = toy_mw_v3 + the WideFull
# collection of 12/18-19 (uniform over [3.20,3.55]x[0.69,1.00] incl. the Layout C cells, 30% near dev-wide s8000
# failures). Same recipe as v3, from scratch. V4_TFS overrides the image transforms only if the light-intensity sweep
# (decided before it ran: >=2 failures among its 8 non-reference episodes) asks for wider brightness jitter.
# Usage: [STEPS=240000] [V4_TFS=...] v4one <seed> <gpu>
if [ "${1:-}" = v4one ]; then
  S=$2; G=$3; N=act_toy_mw4_s$S; T=${V4_TFS:-$TFS}
  launch $N $G ".venv/bin/lerobot-train --dataset.repo_id=ethan_local/toy_mw_v4 --dataset.root=datasets/ethan_local/toy_mw_v4 \
    --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
    --batch_size=32 --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --save_freq=20000 --log_freq=200 --num_workers=8 --wandb.enable=false --policy.type=act \
    --policy.chunk_size=50 --policy.n_action_steps=50 --seed=$S --steps=${STEPS:-240000} \
    --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$T'"
fi

# ---- 12/19 v5 (round 19): toy_mw_v5 = toy_mw_v4 + the overnight collection (55% uniform, 20% near dev-wide s8000
# failures, 25% course default layout). Same recipe, from scratch. Usage: [STEPS=240000] v5one <seed> <gpu>
if [ "${1:-}" = v5one ]; then
  S=$2; G=$3; N=act_toy_mw5_s$S; T=$TFS
  launch $N $G ".venv/bin/lerobot-train --dataset.repo_id=ethan_local/toy_mw_v5 --dataset.root=datasets/ethan_local/toy_mw_v5 \
    --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
    --batch_size=32 --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=2e-5 \
    --save_freq=20000 --log_freq=200 --num_workers=8 --wandb.enable=false --policy.type=act \
    --policy.chunk_size=50 --policy.n_action_steps=50 --seed=$S --steps=${STEPS:-240000} \
    --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$T'"
fi
