# 3. Policy Training

> Draft for the group report, Section 3 (per spec §6.3). Task: Toy Blocks Collection.
> Rewritten 2026-12-16: ACT is now the main model (the 12/12 draft, which described Diffusion
> Policy as primary, is kept in `docs/.versions/`). Every number below was read back from the
> `train_config.json` stored inside each checkpoint, not from the command lines we typed.
> Items marked **[TBD 12/18]** depend on the final model selection.

## 3.1 Model Architecture

We use **ACT (Action Chunking Transformer)** from the LeRobot ecosystem, unmodified. All our
design effort went into the training data and the training configuration, so differences
between our runs stay attributable to those.

ACT is a conditional VAE. During training, a small transformer encoder compresses the
ground-truth action chunk (and the current joint state) into a 32-D latent "style" variable;
the policy decoder then predicts the whole chunk from the camera images, the joint state and
that latent. At test time the latent is set to zero (its prior mean), so the policy outputs a
single deterministic chunk. The KL term keeps the latent close to the prior.

| Component | Setting |
|---|---|
| Camera inputs | `observation.images.wrist`, `observation.images.front`, both 480 × 640 × 3 |
| Proprioception | `observation.state`, 9-D (7 arm joints + 2 finger joints) |
| Action space | 8-D (7 arm joint targets + gripper) |
| Vision backbone | ResNet-18, ImageNet-pretrained (`IMAGENET1K_V1`), shared by both cameras |
| Transformer | `dim_model` 512, 8 heads, feed-forward 3,200, dropout 0.1, 4 encoder layers, 1 decoder layer |
| CVAE | `use_vae: true`, latent 32-D, KL weight 10 |
| Chunk size | 100 actions (candidate B: 50) |
| Executed actions per inference (`n_action_steps`) | equal to the chunk size (open loop) |
| Temporal ensembling | off (see 3.3) |
| Normalisation | mean/std for images, state and action |

**Why ACT.** In our first iteration we also trained Diffusion Policy. After the TA's
2026-12-14 control hotfix (joint damping changed to 10), all earlier rollouts became invalid;
we re-evaluated on the new controller, our two Diffusion checkpoints succeeded in 0 of
their first 3 episodes combined, and we stopped spending evaluation time on them. All results in Section 4 are ACT.

**The open-loop interval.** With `n_action_steps` = 100 the robot executes 100 predicted
actions (1.67 s at 60 Hz) before it looks at the cameras again. Candidate B halves this to 50
(0.83 s). This is the one architectural knob we vary.

## 3.2 Training Procedure

### Starting point

Every run trains the policy **from scratch** (`pretrained_path: null`); the only pretrained
component is the ImageNet ResNet-18 backbone, which is LeRobot's default for ACT. Three runs
were *continued* from their own 100K checkpoint to 200K with an identical configuration
(`act_toy_merged_s2_200k`, `act_toy_mw_200k`, `act_toy_mw_aug_200k`); because the learning
rate is constant (no scheduler), continuing is equivalent to training longer, except that
the data order is reshuffled at the restart.

### Datasets

All demonstrations come from scripted state machines on the Franka Panda at 60 Hz; no
keyboard teleoperation was used. Every demonstration ends with all three blocks inside the
box; we checked this offline on the final training set with the official success test
(`toys_in_box` of the graded evaluation applied to the last frame's recorded block poses):
299 of 299 pass, and 0 of 299 have any block in the box at frame 0.

| Dataset | Episodes | Frames | Block start positions | Collector |
|---|---|---|---|---|
| `toy_v1` | 54 | 130,950 | course default config, each block ±5 cm around its default spot | course state machine |
| `toy_aligned_v1` | 60 | 145,500 | copied from the graded evaluation, each block ±3 cm | course state machine |
| `toy_merged_v2` | 114 | 276,450 | `toy_v1` + `toy_aligned_v1` | — |
| `toy_wide_*` | 185 | 448,625 | each block independently uniform over x 3.22–3.53, y 0.69–0.97 (31 × 28 cm) | our wide state machine |
| `toy_mw_v2` | 299 | 725,075 | `toy_merged_v2` + all wide episodes | — |

`toy_wide_*` is `toy_wide_all` (43 episodes) plus four collection runs after the hotfix
(`toy_wide_d10_a`–`d`, 142 episodes). The wide layout keeps every pair of blocks ≥ 8.5 cm
apart and ≥ 24 cm from the box centre, and **never** places any block within ±4 cm of its
position in our held-out "Layout C", so that layout stays unseen. Lighting during wide collection is
drawn from intensity 2,000–9,000 and colour temperature 2,500–7,500 K, wider than the graded
evaluation (2,500–8,000; 3,000–6,500 K).

**Our wide state machine** (`datagen/state_machine/toy_blocks_collection_wide.py`) changes
the course collector in two ways, both drawn once per episode: (1) during the first 100
steps of each move to a block (phase 0, "move above object") the target is shifted horizontally by up to 2.5 cm and then returns
to the true block, so the data contains small corrections toward the block; (2) the hover
height is U(0.27, 0.33) m and the carry height U(0.37, 0.43) m instead of fixed 0.30 / 0.40 m.
The recorded action is what the controller actually commanded (no relabelling).

Merging was done with `tools/merge_toy_datasets.py`. We verified the merged `toy_mw_v2`
against its six sources: per-episode actions, states and block poses are bit-identical,
both camera streams decode at every source boundary, and `stats.json` matches statistics
recomputed over all frames (max difference 2.3 × 10⁻⁶).

### Hyperparameters

| Parameter | M200k (current final model) | Candidates A / B | Source |
|---|---|---|---|
| Dataset | `toy_merged_v2` | `toy_mw_v2` | our choice |
| Optimiser | AdamW, betas (0.9, 0.999), weight decay 10⁻⁴ | same | LeRobot ACT default |
| Learning rate (transformer / backbone) | 1 × 10⁻⁵ / 1 × 10⁻⁵ | 2 × 10⁻⁵ / 2 × 10⁻⁵ | default / ours (scaled with batch) |
| LR schedule | none (constant) | none | LeRobot ACT default |
| Gradient clipping | norm 10 | norm 10 | default |
| Batch size | 8 | 32 | ours |
| Steps | 200,000 | 80,000 | ours |
| Epochs (samples seen / frames) | 5.8 | 3.5 | derived |
| Image augmentation | off | brightness and contrast, each ×[0.8, 1.2], at most 2 per sample | ours |
| Seed | 1000 (second seed: 2000) | 1000 (second seed: 2000) | ours |

**Why the candidates use batch 32 and lr 2 × 10⁻⁵.** `toy_mw_v2` is 2.6× larger than
`toy_merged_v2`. Keeping batch 8 and 100K steps would have given barely one epoch; batch 32
for 80K steps gives 3.5 epochs and finishes in about 10 hours. We doubled the learning rate
for the 4× larger batch. (A practical note for anyone reproducing this: in LeRobot's ACT
the learning rate must be set with `--policy.optimizer_lr` and
`--policy.optimizer_lr_backbone`; `--optimizer.lr` is silently overridden by the policy
preset.)

**Why augmentation is photometric only.** The private test changes block positions, so
spatial augmentation (crops, shifts) was tempting. But the front camera is fixed, so a
block's pixel position tells the policy where the block is on the table; shifting the image
without changing the joint targets would teach it the wrong pixel-to-position mapping. We covered position
variation with data instead (the wide collection) and kept augmentation to lighting.

### Training runs

| Run | Dataset | Steps | Purpose |
|---|---|---|---|
| `act_toy_before` | `toy_v1` | 100K | first iteration (course default layout) |
| `act_toy_after` | `toy_aligned_v1` | 100K | evaluation-aligned data |
| `act_toy_merged` (M100k) | `toy_merged_v2` | 100K | merged data |
| `act_toy_merged_200k` (**M200k**) | `toy_merged_v2` | 200K | longer training; **current final model** |
| `act_toy_merged_s2_200k` | `toy_merged_v2` | 200K | second seed of M200k |
| `act_toy_mw_200k` (W200k) | `toy_mw_v1` (+43 wide) | 200K | first wide-data test |
| `act_toy_mw_aug_200k` (WA200k) | `toy_mw_v1` | 200K | + photometric augmentation |
| `act_toy_mw2_A` / `_B` | `toy_mw_v2` | 80K | chunk 100 / chunk 50 (single-factor) |
| `act_toy_mw2_A_s2000` / `_B_s2000` | `toy_mw_v2` | 80K | second seeds of A / B |

**Seeds.** The same configuration trained with seed 1000 and seed 2000 scored 18/20 and
11/20 on the official evaluation (M200k vs its second seed). A difference between two
configurations is therefore only meaningful if it is larger than that, and we report both
seeds. **[TBD 12/18: final model and the seed-2000 results of the winner.]**

### Model selection rule (fixed before the candidates were evaluated)

A candidate replaces M200k only if it reaches ≥ 16/20 on the official evaluation, ≥ 10/20 on
the course default layout, and at least 8 more successes than M200k on the same 40
wide-layout episodes (M200k: 0/40). We wrote the rule down before seeing any candidate
result, so the choice of model cannot be tuned to the numbers.

## 3.3 Rollout-time configuration

`n_action_steps` and ACT's temporal ensembling are inference settings stored in the
checkpoint's `config.json`; the leaderboard evaluation reads them from there. Changing them
does not change the weights, so we test them on a trained checkpoint instead of retraining.
We compare executing 100, 75 or 50 actions per inference and temporal ensembling (inference
at every step, exponentially weighted average of the overlapping chunks, coefficient 0.01)
on 20 wide-layout episodes. A setting is adopted only if it adds at least 4/20 successes and
keeps the official and default-layout thresholds above. **[TBD 12/18: result.]**

## 3.4 Compute

Training ran on NVIDIA RTX A6000 GPUs (one run per GPU, each job limited to 16 GB of system
memory on a shared server). With four ACT runs in parallel at batch 32 we measured about
2.1 steps/s once the dataset was held in the page cache (reading it from the shared hard
disk slowed data loading from 0.03 to 0.3–0.6 s per step). Evaluation runs on a separate
machine with Isaac Sim, one episode per process, about 15–20 minutes per 60-second episode
under load.
