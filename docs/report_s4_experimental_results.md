# 4. Experimental Results

> Draft for the group report, Section 4 (per spec §6.3). Task: Toy Blocks Collection.
> First draft 2026-12-16. Every number comes from a rollout log in
> https://huggingface.co/datasets/ethan0912/G10_rollout_logs (see its `manifest.csv`).
> All rollouts were run **after** the TA's 2026-12-14 control hotfix (joint damping 10,
> fixed seeding); results from before the hotfix are void and not reported.
> **[TBD 12/18]** marks numbers that depend on the final model selection;
> **[coverage]** marks the parts produced with the store tools (owner: 阮秋恆).

## 4.0 Evaluation protocol

* **Success criterion (official).** An episode succeeds when all three blocks lie inside the
  storage box (each block's root inside the box walls shrunk by 1 cm, and between the box
  bottom and 11 cm above it, `toys_in_box` in `eval/toy_blocks_collection_eval.py`) within
  the 60-second episode.
* **Number of trials.** 20 episodes per setting for model comparison, 50 for the held-out
  tests of the final model, one episode per simulator process (`num_envs = 1`), evaluation
  seed 42 unless stated. Every model in a comparison sees the same 20 start states.
* **Evaluation settings.** Besides the official evaluation we built diagnostic variants that
  change only the randomization (same scene, robot, success check):

| Setting | Block start positions | Lighting |
|---|---|---|
| Official | graded evaluation (green 3.42–3.48 / 0.79–0.85, blue 3.30–3.36 / 0.79–0.85, red 3.36–3.42 / 0.69–0.75) | 2,500–8,000; 3,000–6,500 K |
| Default layout | course default collection config (layout of `toy_v1`) | 4,500–5,500; 5,300–5,900 K |
| Wide (dev) | each block uniform over x 3.22–3.53, y 0.69–0.97, Layout C excluded (same rule as our wide data) | 2,000–9,000; 2,500–7,500 K |
| Held-out positions ("Layout C") | a fixed layout never used in training, ±3 cm | as official |
| Held-out lighting | official positions | intensity 1,500–1,900 or 9,100–9,500 (outside everything we collected); 3,000–6,500 K |
| Held-out both | Layout C | held-out lighting |

The public leaderboard uses exactly the official ranges; the private leaderboard uses an
undisclosed configuration "to assess unseen scenarios", which is why we test the others.

## 4.1 Data Quality Analysis

**[coverage]** Selected generalization axes, spec requirements and the reasons for the chosen
values; `store.py verify` results (which requirements are met and which are not); coverage
figures for `toy_v1`, `toy_aligned_v1`, `toy_merged_v2`, `toy_wide_all`, `toy_mw_v2`.

**Within vs beyond coverage.** The clearest case is our first iteration. Each single-layout
dataset produces a policy that works only where its data is:

| Policy (training data) | Official layout | Default layout |
|---|---|---|
| `act_toy_before` (`toy_v1`, default layout) | 0/20 | **15/20** |
| `act_toy_after` (`toy_aligned_v1`, official layout) | **12/20** | 0/20 |
| `act_toy_merged` (both, 100K) | 15/20 | 13/20 |

**[coverage: `store.py compare` of these post-hotfix rollouts against each dataset's coverage.]**
Success follows the data almost one-to-one: a 0/20 in a layout the data does not cover, and the
merged data recovers both. In the spec's words, the low success outside coverage points to
missing data rather than to the model.

**Is the data sufficient?** For the official and default layouts, yes. For unseen block
positions, no: the final model trained on `toy_merged_v2` scores 0/50 on held-out positions
and 0/40 on the wide layout (4.3). This is what drove the next collection iteration: 185
episodes with each block placed independently over a 31 × 28 cm area (`toy_wide_*`,
Section 3.2), merged into `toy_mw_v2` (299 episodes). **[TBD 12/18: whether it helped.]**

## 4.2 Training curves

**[figure]** Training loss vs step for M100k/M200k, M200k seed 2000, W200k, WA200k and
candidates A/B (CSV files in `outputs/loss_curves/`, one point every 200 steps).

All runs converge smoothly with no divergence. The loss falls from about 0.84 in the first
5K steps to 0.032 at 100K and 0.024 at 200K (M200k). Two observations matter for model
selection:

* **Loss does not predict success.** M200k with seed 1000 and seed 2000 end at almost the same
  loss (0.024 vs 0.025), yet score 18/20 and 11/20 on the official evaluation.
* **Adding wide data barely changes the loss** (W200k 0.027, WA200k 0.027 at 200K), but it
  changes behaviour a lot (4.3). We therefore select models only by rollouts.

## 4.3 Policy success rates

### Model comparison (20 episodes each)

| Model | Training data | Official | Default layout | Wide (dev, seed 7000) |
|---|---|---|---|---|
| M100k | `toy_merged_v2`, 100K | 15/20 | 13/20 | — |
| **M200k** (current final) | `toy_merged_v2`, 200K | **18/20** | 12/20 | 0/20 |
| M200k, seed 2000 | same, second seed | 11/20 | 12/20 | — |
| W200k | `toy_mw_v1` (+43 wide) | 13/20 | 1/20 | 4/20 |
| WA200k | `toy_mw_v1` + photometric aug | 16/20 | 5/20 | 3/20 |
| Candidate A (chunk 100) | `toy_mw_v2`, 80K | **[TBD]** | **[TBD]** | **[TBD]** |
| Candidate B (chunk 50) | `toy_mw_v2`, 80K | **[TBD]** | **[TBD]** | **[TBD]** |

* Training longer helps on the official layout (M100k 15 → M200k 18).
* The **seed gap** (18 vs 11 with identical data and settings) is as large as any difference
  between configurations; a single-seed difference of a few episodes is not evidence.
* The first wide data (43 episodes) bought a little wide-layout success (0 → 3–4/20) and cost
  a lot on the default layout (12 → 1–5/20). That is why we collected 4× more wide data and
  retrained instead of adopting W/WA.

### Generalization of the current final model (M200k)

| Test | Episodes | Success |
|---|---|---|
| Official | 20 | 18/20 |
| Official, stricter: blocks inside (5 mm below the rim) and gripper open, held for 4 s | 50 | 46/50 |
| Held-out lighting (outside the training range) | 50 | **45/50** |
| Held-out positions (Layout C) | 50 | **0/50** |
| Held-out positions and lighting | 20 | 0/20 |
| Wide layout (seed 8000) | 40 | 0/40 |

Lighting generalizes; block positions do not. The model succeeds only where its training data
placed the blocks.

### Inference-time settings

On WA200k (the model that has wide data), 20 wide-layout episodes with the same start states:
executing 100 actions per inference 5/20, 75 actions 8/20, 50 actions 8/20, temporal ensembling
(coefficient 0.01) 8/20. We had fixed in advance that a setting is adopted only with at least
+4/20; none reached it, so the final model keeps executing the full chunk.

### Final model **[TBD 12/18]**

Selection rule (fixed before the candidates were evaluated, Section 3.2), result, second-seed
result, held-out Layout C (50 episodes) of the selected model, public leaderboard score.

## 4.4 Failure analysis

We labelled every failed episode automatically from the logged final block poses
(`tools/failure_labels.py`): *no contact* (no block moved more than 1 cm), *touched, none in
the box*, or *partially done* (1–2 blocks in the box).

| M200k on | Failures | No contact | Touched, none in box | Partially done |
|---|---|---|---|---|
| Official | 2 | 0 | 2 | 0 |
| Default layout | 8 | 1 | 7 | 0 |
| Held-out positions (Layout C) | 50 | 21 | 27 | 2 |
| Held-out positions and lighting | 20 | 7 | 12 | 1 |
| Wide layout (seed 7000) | 20 | 9 | 5 | 6 |
| Wide layout (seed 8000) | 40 | 12 | 17 | 11 |

On unseen positions, roughly a third to a half of the failures never touch a block: the arm
moves to where blocks were in the training data. Most of the rest reach a block but fail to
grasp it or knock it away. Videos: https://huggingface.co/datasets/ethan0912/G10_videos
(`official_success/`, `unseen_layout_failures/`).

**[figure]** Screenshots of a successful official rollout (approach, grasp, release) and a
wide-layout failure.
