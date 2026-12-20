"""Compare ACT checkpoints WITHOUT the simulator, on demonstrations they were not trained on.

    python offline_check.py <toy_mw_v4 folder> <checkpoint> [<checkpoint> ...]

Uses episodes 413-515 of G10_toy_mw_v4. They were added after toy_mw_v2 and v3, so models trained on
those sets never saw them. In 17 of them a block starts inside its own held-out "Layout C" area.
Reported: mean error (degrees) of the predicted arm joints over the next 50 steps, only while the arm
moves towards a block, which is when the model must know where that block is. Lower is better.
This is a hint, not a success rate: only the simulator shows whether the blocks end up in the box.
If <checkpoint>/../aux_head.safetensors exists, the block-position error (cm) is printed as well.
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_aux_pos import BLOCKS, FRONT, HEAD_FILE, PositionHead, column, load_positions  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402

FIRST_NEW, CYCLE, CHUNK = 413, 810, 50  # 810 scripted steps per block: 350 reaching, then grasp/place
REACH = (0, 120, 240)  # sampled steps of each reach; +50 still lies within the reach
C_XY = np.array([(3.38, 0.72), (3.49, 0.90), (3.26, 0.94)])


def main() -> None:
    root, ckpts = Path(sys.argv[1]), sys.argv[2:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        import torchcodec  # noqa: F401  (much faster than pyav here)
        backend = "torchcodec"
    except (ImportError, RuntimeError):
        backend = "pyav"
    ds = LeRobotDataset("local/v4", root=root, video_backend=backend)
    pos = load_positions(root)
    tab = [pq.read_table(f, columns=["action"]) for f in sorted((root / "data").rglob("*.parquet"))]
    action = torch.from_numpy(np.concatenate([column(t, "action") for t in tab]))

    starts = ds.meta.episodes["dataset_from_index"][FIRST_NEW:]
    rows = [(s + b * CYCLE + r, b) for s in starts for b in range(3) for r in REACH]
    idx = torch.tensor([i for i, _ in rows])
    block = np.array([b for _, b in rows])
    start_xy = torch.stack([pos[s] for s in starts]).view(-1, 3, 3)[..., :2].numpy()
    in_c = (np.abs(start_xy - C_XY) <= 0.04).all(-1)  # (episodes, blocks)
    in_c = np.array([in_c[e, b] for e in range(len(starts)) for b in range(3) for _ in REACH])

    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=16, num_workers=6)
    models = []
    for c in ckpts:
        policy = ACTPolicy.from_pretrained(c).to(device).eval()
        pre, post = make_pre_post_processors(
            policy.config, pretrained_path=c, preprocessor_overrides={"device_processor": {"device": device}}
        )
        feats, head = [], None
        if (f := Path(c).parent / HEAD_FILE).is_file():
            head = PositionHead(policy.config.dim_model).to(device)
            head.load_state_dict(load_file(str(f)))
            policy.model.encoder_img_feat_input_proj.register_forward_hook(lambda _m, _i, o, f=feats: f.append(o))
        models.append((c, policy, pre, post, feats, head, [], []))

    n = 0
    with torch.no_grad():
        for batch in loader:
            obs = {k: v for k, v in batch.items() if k.startswith("observation.")}
            ids = idx[n : n + len(batch["index"])]
            assert torch.equal(ids, batch["index"].view(-1))
            n += len(ids)
            truth = torch.stack([action[i : i + CHUNK, :7] for i in ids.tolist()])
            for _, policy, pre, post, feats, head, errs, perrs in models:
                feats.clear()
                pred = post(policy.predict_action_chunk(pre(dict(obs))))[:, :CHUNK, :7].cpu()
                errs.append((pred - truth).abs().mean((1, 2)) * 180 / np.pi)
                if head is not None:
                    p = head(feats[list(policy.config.image_features).index(FRONT)]) * head.std + head.mean
                    perrs.append((p.cpu() - pos[ids]).view(-1, 3, 3)[..., :2].norm(dim=-1) * 100)

    print(f"\n{len(starts)} unseen demos, {len(idx)} moments while reaching "
          f"({in_c.sum()} towards a block in its Layout C area)")
    print("Arm error in degrees, lower is better")
    print(f"{'all':>6} {'green':>6} {'blue':>6} {'red':>6} {'LayoutC':>8}   checkpoint")
    for c, *_, errs, perrs in models:
        e = torch.cat(errs).numpy()
        print(f"{e.mean():6.2f} " + " ".join(f"{e[block == b].mean():6.2f}" for b in range(3))
              + f" {e[in_c].mean():8.2f}   {c}")
        if perrs:
            p = torch.cat(perrs).mean(0).tolist()
            print("       block position error (cm): " + ", ".join(f"{b.split('_')[0]} {x:.1f}" for b, x in zip(BLOCKS, p)))


if __name__ == "__main__":
    main()
