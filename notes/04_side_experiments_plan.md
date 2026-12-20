# Side experiments on unseen block positions: plan

Written 2026-12-20. Nothing here has been run on Brev yet. Times marked "est." are guesses.

**Update, 2026-12-20:** only experiment A will be run, with training limited to 10 hours: 60,000 steps
instead of 80,000. The code and the instructions to follow are in `experiments/aux_pos/README.md`.

| | A. Teach the model where the blocks are | B. Retry rule | C. Retry demonstrations |
|---|---|---|---|
| Question | Does learning block positions help on unseen layouts? | Do missed grasps really cause the failures? | Can the model learn to retry by itself? |
| New data | None | None | About 40 demos |
| Training | About 12.5 h on the Brev T4 (est.) | None | About 12.5 h on the Brev T4 (est.) |
| Mainly targets | Unseen positions (Layout C, wide) | Default layout, lighting, wide | Same as B |
| Can be a leaderboard checkpoint | Yes | No, it changes the test script | Yes |
| Order | **1st, overnight** | 2nd, right after | 3rd, only if time remains |

**Reference model:** M_lock = `G10_act_toy_mw2_B_s2000_c160`, trained on `toy_mw_v2` (299 demos).
It scores 19/20 official, 15/20 default, 44/50 unseen lighting, 24/40 wide and 22/50 Layout C.

## A. Teach the model where the blocks are (main experiment)

**Idea.** Every demo already stores the true position of each block in every frame
(`object_position.*`). Training ignores it. We add a small extra output that must predict the three
block positions from the camera images, and add its error to the training loss. This pushes the
model to locate the blocks, not just repeat familiar movements. After training the extra output is
deleted, so the checkpoint is a normal ACT model and needs no position data at test time.

**Why it might work.** In 22 of M_lock's 28 Layout C failures, green and blue reached the box but red
was never touched. One possible reason is that the model does not locate red well in a new place.

**Has the team tried it?** There is no trace of it in the repo branches or the chat. Ask Ethan to confirm.

**Setup.** Change one thing only; everything else is Ethan's recipe.

| Setting | Value |
|---|---|
| Data | `ethan0912/G10_toy_mw_v2` (299 demos, no block in its Layout C area) |
| Model | ACT, chunk 50, batch 32, learning rate 2e-5, same brightness/contrast changes, seed 1000 |
| Steps | 80,000, saving every 20,000 |
| Extra loss | 0.1 x error in predicted x, y, z of the three blocks (weight fixed in advance) |
| Fair baseline | Ethan's `act_toy_mw2_B` at 80,000 steps, same seed, without the extra loss |

**Steps**
1. Laptop: write the training change; run about 50 steps to check that it works, that both losses
   fall, and that the saved checkpoint loads in the unmodified `scripts/rollout.py` code path.
2. Laptop: quick offline score, no simulator. `toy_mw_v4` has 103 demos that M_lock never saw; in 17
   of them a block starts in its own Layout C area. Measure how well each model predicts the
   recorded movements there. This is an early hint, not proof: low error does not guarantee success.
3. Brev: train. Copy every checkpoint off the machine as it is saved.
4. Brev: test on 20 Layout C episodes, then 10 official ones to check that nothing got worse.

**Reading the result (fixed now, before seeing it)**
- At least 6 more successes out of 20 than the baseline: promising, repeat with a second seed.
- Anything smaller: inconclusive. Two seeds of one recipe have already differed by 7 out of 20.
- If Ethan has no 80K baseline, compare with M_lock. It trained twice as long, so only a win for A
  tells us something.

## B. Retry rule (no training)

**Idea.** Keep M_lock unchanged. If the gripper closes on nothing, the test script opens it, moves the
arm back along its last path to above the block, clears the planned actions and lets the model look
again. At most 2 retries per episode.

**Why.** The report draft says missing retries probably limit the model, "but we have not tested
this". This tests it directly.

| Test | M_lock failures | Started with a missed first grasp |
|---|---|---|
| Default layout | 5 of 20 | 4 |
| Unseen lighting | 6 of 50 | 5 |
| Wide layouts | 16 of 40 | 7 |
| Layout C | 28 of 50 | 2 |

So B can help a lot on the default layout, but **hardly at all on Layout C**.

**Detecting a miss.** In the demos the two fingers stay about 2.9 cm apart in total when holding a
block. Pan's throwing script already treats under 0.5 cm per finger as "closed on nothing"; reuse it.

**Steps**
1. Laptop: add the rule to a copy of `scripts/rollout.py`, off by default, logging every retry.
2. Brev: 3 episodes with video to check that the retry movement looks right.
3. Brev: the 20 default-layout episodes (same seed 42) with the rule on. Compare with 15/20.
4. If time remains: 20 wide episodes with the rule on and 20 with it off.

**Reading the result.** Report how many missed grasps were recovered, then the success rate.
- Most misses recovered: the model mainly lacks a second chance, so C is worth doing.
- Few recovered: the model misjudges the position, which supports A.

## C. Retry demonstrations

**Idea.** The scripted robot sometimes misses on purpose (gripper 4-6 cm to the side), then opens,
goes back above the block and grasps correctly. Train on these together with the normal demos.

**What exists.** Pan's throwing script (`swing-toy` branch) already retries when a grasp accidentally
closes on nothing. New here: deliberate misses, in the normal pick-and-place task, to teach recovery.

**Main risk.** The model could learn to miss. Leave the deliberate wrong approach out of the training
loss, so it only learns the recovery.

**Steps**
1. Laptop: extend `toy_blocks_collection_wide.py`. Miss on about 1 in 3 blocks; keep Layout C excluded.
2. Brev: record about 40 demos (3-5 h est.). A retry adds roughly 5 s to a 40 s demo, within the 60 s limit.
3. Brev: train on `toy_mw_v2` plus these demos with the same settings and baseline as A.
4. Brev: test on 20 default-layout and 20 wide episodes. Count recoveries after a miss.

**Go only if** B recovers most misses. Collection, training and testing take about 20 h or more, so
this will probably not finish before the 12/22 deadline. Otherwise it is "future work" in the report.

## Schedule

| When | Where | What |
|---|---|---|
| Tonight, 12/20 | Laptop | Messages below; write and check the code for A and B; offline score of M_lock |
| When Pan finishes (about 05:00 on 12/21, est.) | Brev | Confirm Pan's files are saved, then start A **straight away** |
| About 12.5 h later | Brev | Test A: 3 episodes first to measure the time, then the rest |
| Night of 12/21 | Brev | B on the default layout |
| Morning of 12/22 | - | Results to the report team; copy everything off; agree with Pan before stopping Brev |

The 12.5 h comes from Pan's estimate of about 31 h for 200,000 steps on this T4. If training is slower,
stop at 60,000 steps and compare with Ethan's 60,000-step checkpoint. One 12.5 h run costs about $12.

Waiting until the evening of 12/21 to start A would leave no time for testing before 12/22. A also
cannot meet Ethan's noon 12/21 deadline for private-leaderboard candidates.

## Before starting

- **Use Pan's test fix.** Without `upstream/review/g10-wide-layout-diag`, wide-layout tests can show
  different scenes to different models. It is not merged into `main`.
- **Do not fine-tune.** Ethan's three short fine-tunes scored 1/6, 1/6 and 0/5 on the official test.
  Train from scratch.
- **Do not tune on Layout C.** Run it once per finished model, or it stops being a fair unseen test.
- **Do not leave Brev idle.** The TAs may delete instances that are idle for more than 10 minutes.
- **One job at a time.** Training and the simulator probably do not fit together on the 16 GB T4.

## Questions to send

**Ethan**
1. Have you tried an extra loss that predicts block positions (`object_position.*`)?
2. Can you share `act_toy_mw2_B` at 60K and 80K steps, and any Layout C or wide results for them?
3. What is the latest time a side result can still go into the report?

**Pan**
1. When do you expect to finish, and are your files saved somewhere other than Brev?
2. Can I use the instance right after you, for about 24 hours?
3. Which folder is the repo in?

**Nicole**
1. How many Brev credits are left? I need about $25 for roughly 24 hours.
