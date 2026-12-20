# Experiment A: teach the model where the blocks are

Step-by-step instructions for training on the team's Brev instance after Pan finishes.

**What it does.** This is Ethan's training recipe plus one extra task: while it learns the arm
movements, the model must also predict the positions of the three blocks from the front camera. The
true positions are already stored in the dataset. The goal is better results on block layouts the
model has never seen. The extra part is kept out of the saved model, so the result is a normal ACT
checkpoint.

| | |
|---|---|
| Training data | `ethan0912/G10_toy_mw_v2`, 299 demos |
| Training length | 60,000 steps, about 9.3 h (estimate from Pan's speed on this T4) |
| Time limit | **Saves and stops by itself after 9.75 h**, even if it is not finished |
| Tests afterwards | Extra time, not part of the 9.75 h |
| Cost | About $9 for training, at about $0.93/h |

| File | Purpose |
|---|---|
| `run_on_brev.sh` | The only script you run on Brev |
| `train_aux_pos.py` | The training code |
| `offline_check.py` | Compares models on your laptop, without the simulator |

## Before you start

- [ ] Pan says the training is finished, the files are saved elsewhere, and you can use the instance.
- [ ] Pan tells you **which folder the repo is in**.
- [ ] Nicole confirms there is about $20 of credit left (training plus tests).
- [ ] Ask Ethan for the 60,000-step checkpoint of `act_toy_mw2_B`. It is the fair comparison.

Do not stop, restart or delete the instance while Pan is using it.

## Step 1. Copy the files to Brev (laptop)

```bash
cd ~/physical-ai26-course-project
brev ls
brev copy ./experiments/aux_pos/ hcis-isaacsim5-1-0-4d3291:/home/ubuntu/aux_pos/
```

## Step 2. Connect and set up (Brev)

```bash
brev shell hcis-isaacsim5-1-0-4d3291
```

Everything from here to Step 6 is typed on Brev:

```bash
ls ~/aux_pos                # must list run_on_brev.sh; if it lists another aux_pos folder, use ~/aux_pos/aux_pos
cd ~/aux_pos
nvidia-smi                  # GPU memory should be almost empty
bash run_on_brev.sh setup <folder of Pan's repo>
```

Example: `bash run_on_brev.sh setup ~/workspace/physical-ai26-course-project`

This downloads about 5 GB and needs 25 GB of free disk. It creates `~/expA` and only reads Pan's
folder. It must end with `Setup done`.

## Step 3. Trial run (a few minutes)

```bash
bash run_on_brev.sh check
```

It must end with `Check passed`. Look at two things:

- **Speed:** it prints how many hours 60,000 steps would take. The first steps are slow, so the real
  run is usually faster than this says.
- **GPU peak:** it should stay under about 15 GB. If it says `out of memory`, see "Problems".

## Step 4. Train

```bash
bash run_on_brev.sh train
```

It runs in the background, so you can close the terminal and turn off your laptop. Start it right
after the check: the TAs may delete instances that are idle for more than 10 minutes.

Check on it after 10 minutes, then every few hours:

```bash
bash run_on_brev.sh status
```

A line looks like this (example numbers):

```
[aux] act_loss 0.0812 | position_loss 0.1021 | xy error cm: green 1.9 blue 2.3 red 2.1 | GPU peak 13.4 GB | 3.10 h
```

| What you see | Meaning |
|---|---|
| `act_loss` and `xy error cm` go down | Good. They fall quickly at first, then slowly |
| `xy error cm` still above 10 after 1 hour | Something is wrong. Stop and ask before spending more credit |
| `NOT RUNNING` before 60,000 steps or 9.75 h | It was interrupted: `bash run_on_brev.sh resume` |

A checkpoint is saved every 5,000 steps, so an interruption loses less than an hour.

## Step 5. Test in the simulator

Start this as soon as training ends. First, 3 episodes to see that it works and how long one takes:

```bash
bash run_on_brev.sh test aux layoutc 3
bash run_on_brev.sh status
```

Then one at a time, each after the previous one has finished:

```bash
bash run_on_brev.sh test aux layoutc 20      # main result: unseen positions
bash run_on_brev.sh test aux official 10     # check that the normal task still works
bash run_on_brev.sh results
```

Compare with the baseline on the same 20 starts. If Ethan sends the 60,000-step model, copy it over
from the laptop and test its folder:

```bash
# laptop
brev copy ./checkpoints/<ethan_60k_folder>/ hcis-isaacsim5-1-0-4d3291:/home/ubuntu/ethan60k/
# Brev
bash run_on_brev.sh test ~/ethan60k layoutc 20
```

Without it, use `bash run_on_brev.sh test mlock layoutc 20`. M_lock trained for 160,000 steps, so it
has a big advantage: if A loses to it, that proves nothing.

If time is short, run only `aux layoutc 20` and compare it with the first 20 Layout C episodes in
Ethan's M_lock log.

## Step 6. Save the results, then free the instance

On Brev:

```bash
bash run_on_brev.sh pack     # logs, videos, test results, and the 20K, 40K, 60K and last models
```

On the laptop:

```bash
cd ~/physical-ai26-course-project && mkdir -p outputs/expA
brev copy hcis-isaacsim5-1-0-4d3291:/home/ubuntu/expA/expA_results.tar.gz ./outputs/expA/
tar xzf outputs/expA/expA_results.tar.gz -C outputs/expA
```

Check that the files arrived, ask Pan and the group, and only then stop the instance:
`brev stop hcis-isaacsim5-1-0-4d3291`.

## Reading the result

Decided before training, so the numbers cannot influence the choice:

- **At least 6 more successes out of 20 than the same-steps baseline:** promising. Say "one seed".
- **Smaller difference, either way:** inconclusive. Two runs of one recipe have differed by 7 out of 20.
- **Official test clearly worse (below 7 out of 10):** the extra task hurt the normal behaviour.

## Optional: compare on the laptop, without the simulator (about 2 minutes)

Measures how well each model predicts the arm's movement towards blocks in 103 demos it never saw:

```bash
cd ~/physical-ai26-course-project && source .venv/bin/activate
export LD_LIBRARY_PATH=$HOME/.pixi/envs/ffmpeg7/lib
python experiments/aux_pos/offline_check.py datasets/ethan0912/G10_toy_mw_v4 \
    outputs/expA/train/checkpoints/060000/pretrained_model \
    checkpoints/G10_act_toy_mw2_B_s2000_c160
```

Results for Ethan's models, measured 2026-12-20 (degrees of arm error, lower is better):

| Model | All | Towards a block in its Layout C area |
|---|---|---|
| M_lock (`mw2_B_s2000_c160`) | 0.62 | 0.60 |
| `mw2_B_c160` | 0.61 | 0.68 |
| `merged_200k` (0/50 on Layout C) | 1.55 | 1.68 |

This separates the old model from the new ones, but it is only a hint. The Layout C column uses just
54 moments, and the simulator decides.

## Problems

| Problem | What to do |
|---|---|
| `the GPU is in use` | Someone is still running something. Ask in the group; do not stop it |
| `out of memory` in the check | Check with `nvidia-smi` that nothing else runs. Do not lower the batch size: the comparison would no longer be fair |
| `only N GB free` | Ask Pan what can be removed. Do not delete Pan's files yourself |
| `no simulator environment` | The folder given to `setup` is wrong, or Pan installed the repo inside the noVNC container. Ask Pan |
| You need to stop your own job | `bash run_on_brev.sh stop` |
| The test stops straight away | Read the log that `status` names; ask Pan how the simulator was started |
