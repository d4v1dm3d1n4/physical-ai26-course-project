"""Train ACT with one extra loss: predict where the three blocks are (experiment A).

This wraps `lerobot-train`; no LeRobot or repo file is changed. All normal lerobot-train flags work.
Flags of this script:
    --aux_weight 0.1   weight of the block-position loss (0 = ordinary ACT training)
    --max_hours 9.75   save a checkpoint and stop cleanly after this many hours (0 = no limit)

How it works
  * The datasets store the true position of each block per frame (object_position.<block>), which
    LeRobot ignores. We look the positions up by the frame's global `index`.
  * A small head reads the FRONT camera's image features before they enter the transformer. Those
    features contain only the image: no joint angles and no VAE latent (which sees the future
    actions), so the head cannot cheat. Only the front camera is used because it does not move.
  * loss = ACT loss + aux_weight * L1(predicted - true position), positions normalised per axis.
  * The head is saved next to the model (<step>/aux_head.safetensors), never inside it, so every
    <step>/pretrained_model is an ordinary ACT checkpoint for scripts/rollout.py and the leaderboard.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

import lerobot.policies.act.modeling_act as act
import lerobot.scripts.lerobot_train as lt

BLOCKS = ("green_block", "blue_block", "red_block")
FRONT = "observation.images.front"
HEAD_FILE = "aux_head.safetensors"
LOG_EVERY = 200
HEAD_LR = 1e-3  # for the small head only. At ACT's 2e-5 it hardly learned in a quick test.

ARGS = argparse.Namespace(aux_weight=0.1, max_hours=0.0)
STATE = {"positions": None, "cfg": None, "t0": time.time(), "time_up": False}


class TimeLimit(Exception):
    pass


def column(table, name) -> np.ndarray:
    """A list column as a (rows, dim) array."""
    return np.asarray(table[name].combine_chunks().flatten()).reshape(table.num_rows, -1)


def load_positions(root) -> torch.Tensor:
    """(num_frames, 9): x, y, z of green, blue, red for every frame, ordered by global index."""
    names = [f"object_position.{b}" for b in BLOCKS]
    index, values = [], []
    for f in sorted((Path(root) / "data").rglob("*.parquet")):
        t = pq.read_table(f, columns=["index", *names])
        index.append(t["index"].to_numpy())
        values.append(np.concatenate([column(t, n) for n in names], axis=1))
    index, values = np.concatenate(index), np.concatenate(values).astype(np.float32)
    if not np.array_equal(index, np.arange(len(index))):
        raise RuntimeError("dataset 'index' is not 0..N-1 in file order; position lookup would be wrong")
    if not np.isfinite(values).all():
        raise RuntimeError("object positions contain NaN/inf")
    return torch.from_numpy(values)


class PositionHead(nn.Module):
    """Image features (B, C, H, W) -> 32 keypoints (spatial softmax) -> 9 normalised coordinates."""

    def __init__(self, channels: int, keypoints: int = 32):
        super().__init__()
        self.score = nn.Conv2d(channels, keypoints, kernel_size=1)
        self.out = nn.Sequential(nn.Linear(2 * keypoints, 128), nn.ReLU(), nn.Linear(128, 9))
        # Position statistics of the training set, stored with the head.
        self.register_buffer("mean", torch.zeros(9))
        self.register_buffer("std", torch.ones(9))

    def forward(self, feat):
        b, _, h, w = feat.shape
        p = self.score(feat).flatten(2).softmax(-1).view(b, -1, h, w)
        ys = torch.linspace(-1, 1, h, device=feat.device)
        xs = torch.linspace(-1, 1, w, device=feat.device)
        kp = torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], dim=1)
        return self.out(kp)


class AuxACTPolicy(act.ACTPolicy):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        # Do not disturb the random stream: with the same --seed, the ACT weights and the order of
        # the training samples stay identical to an ordinary lerobot-train run.
        cpu = torch.get_rng_state()
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.aux_head = PositionHead(config.dim_model)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        self._front = list(config.image_features).index(FRONT)
        self._feats = []
        self.model.encoder_img_feat_input_proj.register_forward_hook(
            lambda _m, _i, out: self._feats.append(out)
        )
        self._meter = []

    def get_optim_params(self):
        head = {id(p) for p in self.aux_head.parameters()}
        groups = super().get_optim_params()
        for group in groups:  # ACT keeps its own learning rates
            group["params"] = [p for p in group["params"] if id(p) not in head]
        return [*groups, {"params": list(self.aux_head.parameters()), "lr": HEAD_LR}]

    def forward(self, batch):
        self._feats.clear()
        loss, info = super().forward(batch)
        feat = self._feats[self._front]
        self._feats.clear()
        table = STATE["positions"]
        if table.device != feat.device:
            table = STATE["positions"] = table.to(feat.device)
        target = table[batch["index"].to(feat.device).long().view(-1)]
        head = self.aux_head
        pred = head(feat)
        aux = F.l1_loss(pred, (target - head.mean) / head.std)
        with torch.no_grad():
            err = ((pred * head.std + head.mean - target).view(-1, 3, 3)[..., :2]).norm(dim=-1).mean(0)
            self._meter.append(torch.cat([torch.stack([loss.detach(), aux.detach()]), err]))
        if len(self._meter) >= LOG_EVERY:
            m = torch.stack(self._meter).mean(0).tolist()
            self._meter.clear()
            logging.info(
                "[aux] act_loss %.4f | position_loss %.4f | xy error cm: green %.1f blue %.1f red %.1f"
                " | GPU peak %.1f GB | %.2f h",
                m[0], m[1], *(100 * e for e in m[2:]),
                torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
                (time.time() - STATE["t0"]) / 3600,
            )
        info["position_loss"] = aux.item()
        if ARGS.max_hours and not STATE["time_up"] and time.time() - STATE["t0"] > ARGS.max_hours * 3600:
            STATE["time_up"] = True
            STATE["save_freq"], STATE["cfg"].save_freq = STATE["cfg"].save_freq, 1  # makes lerobot-train save right after this step
            logging.info("[aux] time limit reached: saving and stopping")
        return loss + ARGS.aux_weight * aux, info

    # ---- keep the head out of the model file ---------------------------------------------------
    def _save_pretrained(self, save_directory):
        head = {k: v.detach().cpu().contiguous() for k, v in self.aux_head.state_dict().items()}
        module = self._modules.pop("aux_head")
        try:
            super()._save_pretrained(save_directory)
        finally:
            self._modules["aux_head"] = module
        save_file(head, str(Path(save_directory).parent / HEAD_FILE))

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, **kwargs):
        policy = super().from_pretrained(pretrained_name_or_path, **kwargs)
        head = Path(pretrained_name_or_path).parent / HEAD_FILE
        if not head.is_file():
            raise FileNotFoundError(f"cannot resume: {head} is missing")
        policy.aux_head.load_state_dict(load_file(str(head)))
        return policy


def install() -> None:
    make_dataset, make_policy, save_checkpoint = lt.make_dataset, lt.make_policy, lt.save_checkpoint

    def _make_dataset(cfg):
        dataset = make_dataset(cfg)
        if cfg.policy.type != "act" or cfg.dataset.episodes is not None or cfg.dataset.streaming:
            raise ValueError("experiment A supports --policy.type=act on a whole, local dataset only")
        STATE["cfg"], STATE["positions"] = cfg, load_positions(dataset.root)
        if len(STATE["positions"]) != dataset.num_frames:
            raise RuntimeError(f"{len(STATE['positions'])} positions for {dataset.num_frames} frames")
        logging.info("[aux] block positions loaded: %d frames, weight %g", dataset.num_frames, ARGS.aux_weight)
        return dataset

    def _make_policy(*args, **kwargs):
        policy = make_policy(*args, **kwargs)
        pos = STATE["positions"]
        policy.aux_head.mean.copy_(pos.mean(0))
        policy.aux_head.std.copy_(pos.std(0).clamp_min(1e-4))
        return policy

    def _save_checkpoint(checkpoint_dir, *args, **kwargs):
        if STATE["time_up"]:
            STATE["cfg"].save_freq = STATE["save_freq"]  # store the real value for a later resume
        save_checkpoint(checkpoint_dir, *args, **kwargs)
        if STATE["time_up"]:
            lt.update_last_checkpoint(checkpoint_dir)
            raise TimeLimit(checkpoint_dir)

    act.ACTPolicy = AuxACTPolicy
    lt.make_dataset, lt.make_policy, lt.save_checkpoint = _make_dataset, _make_policy, _save_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--aux_weight", type=float, default=0.1)
    p.add_argument("--max_hours", type=float, default=0.0)
    _, rest = p.parse_known_args(namespace=ARGS)
    sys.argv = [sys.argv[0], *rest]
    install()
    try:
        lt.main()
    except TimeLimit as stop:
        logging.info("[aux] stopped at the time limit; last checkpoint: %s", stop)


if __name__ == "__main__":
    main()
