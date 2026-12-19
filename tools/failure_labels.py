"""Label every rollout episode of the Toy Blocks task with a coarse failure type.

Usage:
    python tools/failure_labels.py <rollout.jsonl> [<rollout.jsonl> ...] > failure_labels.csv

Input: the JSONL files that scripts/rollout.py writes to outputs/rollout/ (one header row,
then one row per episode with factors.object_position = start pose and
factors.final_placement = where each block ended up, in storage-box coordinates).

Output (CSV, one row per episode):
    file, task, checkpoint, episode, status, n_inside, green, blue, red, label
where each block column is one of
    in    -- the rollout's own final_placement says the block is inside the box
    moved -- outside the box, but more than 1 cm away from where it started
    still -- outside the box and within 1 cm of its start position (never touched)
and label is
    success              -- status == 'succeeded' (the official success check)
    no_contact           -- failed, every block is 'still'
    touched_none_inside  -- failed, no block inside, at least one block 'moved'
    partial_inside       -- failed, 1 or 2 blocks inside

Notes:
  * final_placement gives offsets (dx, dy) in the box frame. The box is yawed 90 deg, so
    world = box_xy + (-dy, dx). We checked this conversion on blocks the robot never touched:
    their converted final position equals their start position.
  * 'final_placement' is read from the episode row; it is a snapshot taken by the evaluation
    script, so use 'status' (not n_inside) as the success criterion.
  * The 1 cm threshold only separates "touched" from "untouched"; blocks never drift on their own.
"""
import csv
import json
import math
import os
import sys

BLOCKS = ["green_block", "blue_block", "red_block"]


def to_world(header, d):
    bx, by = header["fixed_objects"]["storage_box"]["pos"][:2]
    return bx - d["dy"], by + d["dx"]


def label_file(path, writer):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    header = rows[0]
    ckpt = header.get("checkpoint", "")
    ckpt = ckpt.split("/train/")[-1].split("/")[0] if "/train/" in ckpt else ckpt
    for i, ep in enumerate(r for r in rows if r.get("type") == "episode"):
        fp = ep["factors"]["final_placement"]["objects"]
        start = ep["factors"]["object_position"]
        state = {}
        for b in BLOCKS:
            d = fp[b]
            if d["inside"]:
                state[b] = "in"
                continue
            wx, wy = to_world(header, d)
            sx, sy = start[b][:2]
            state[b] = "moved" if math.hypot(wx - sx, wy - sy) > 0.01 else "still"
        n_in = sum(v == "in" for v in state.values())
        n_mv = sum(v == "moved" for v in state.values())
        if ep["status"] == "succeeded":
            label = "success"
        elif n_in == 0 and n_mv == 0:
            label = "no_contact"
        elif n_in == 0:
            label = "touched_none_inside"
        else:
            label = "partial_inside"
        writer.writerow([os.path.basename(path), header.get("task", ""), ckpt, i, ep["status"], n_in,
                         state["green_block"], state["blue_block"], state["red_block"], label])


def main():
    w = csv.writer(sys.stdout)
    w.writerow(["file", "task", "checkpoint", "episode", "status", "n_inside", "green", "blue", "red", "label"])
    for p in sys.argv[1:]:
        label_file(p, w)


if __name__ == "__main__":
    main()
