"""G10 addition (2026-12-16, review round 15): WIDE task with a slightly EXTENDED block region.

Why
---
Model B (trained with the wide data) failed 8/20 episodes of the course's default layout; 5 of those had
the green block outside the wide region (x < 3.22 or y > 0.97) -- the default layout's green block is
jittered over x 3.20-3.30, y 0.90-1.00, a strip of which the wide task never covered.

Rule (per env, per episode)
---------------------------
  * with prob. 0.5: exactly the wide rule (sample_wide_layout in toy_blocks_collection_wide_env_cfg.py)
  * with prob. 0.5: "band" layout -- all three blocks ~ U(EXT_X x EXT_Y) = (3.20, 3.55) x (0.69, 1.00), and
    ONE block (green 0.5 / blue 0.25 / red 0.25) must lie in the new band, i.e. inside the extended
    region but outside the old wide region (3.22, 3.53) x (0.69, 0.97).
  * the same constraints as the wide task: pairs >= 0.085 m apart, every block >= 0.24 m from the box
    centre, and no block inside its own colour's held-out Layout C box (+-4 cm).

The wide task file is NOT modified: reset_blocks_wide / REGION_X / REGION_Y also drive the frozen
dev-wide evaluation (diag/_heldout_common.py), so this file only imports them.
Lighting and instruction wording are inherited unchanged from ToyBlocksCollectionWideEnvCfg; the
scripted collector is the same customized wide state machine (registered in scripts/datagen/generate.py).
"""

import torch
from isaaclab.utils import configclass

from .toy_blocks_collection_wide_env_cfg import (
    BLOCKS,
    BOX_XY,
    LAYOUT_C,
    LAYOUT_C_EXCLUDE_HALF,
    MAX_TRIES,
    MIN_BOX_DIST,
    MIN_PAIR_DIST,
    REGION_X,
    REGION_Y,
    ToyBlocksCollectionWideEnvCfg,
    reset_blocks_wide,
    sample_wide_layout,
)

EXT_X = (3.20, 3.55)
EXT_Y = (0.69, 1.00)
BAND_PROB = 0.5                    # share of episodes that use the band layout
BAND_BLOCK_PROBS = (0.5, 0.25, 0.25)  # which block is forced into the band: green / blue / red


def sample_band_layout(n: int, device, generator=None) -> torch.Tensor:
    """(n, 3, 2) world-xy: all blocks in the extended region, one chosen block in the new band."""
    out = torch.empty(n, len(BLOCKS), 2, device=device)
    which = torch.multinomial(
        torch.tensor(BAND_BLOCK_PROBS, device=device).expand(n, -1), 1, generator=generator
    ).squeeze(1)  # (n,) index of the block that must be in the band
    todo = torch.arange(n, device=device)
    lo = torch.tensor([EXT_X[0], EXT_Y[0]], device=device)
    hi = torch.tensor([EXT_X[1], EXT_Y[1]], device=device)
    box = torch.tensor(BOX_XY, device=device)
    excl = torch.tensor([LAYOUT_C[b] for b in BLOCKS], device=device)
    for _ in range(MAX_TRIES * 5):  # the band is ~20% of the extended area, so allow more tries
        if len(todo) == 0:
            break
        xy = lo + (hi - lo) * torch.rand(len(todo), len(BLOCKS), 2, device=device, generator=generator)
        d = torch.cdist(xy, xy) + torch.eye(len(BLOCKS), device=device) * 1.0
        ok = (d >= MIN_PAIR_DIST).flatten(1).all(dim=1)
        ok &= ((xy - box).norm(dim=-1) >= MIN_BOX_DIST).all(dim=1)
        ok &= ~((xy - excl).abs() <= LAYOUT_C_EXCLUDE_HALF).all(dim=-1).any(dim=1)
        b = xy[torch.arange(len(todo), device=device), which[todo]]  # (k, 2) the forced block
        in_old = (b[:, 0] >= REGION_X[0]) & (b[:, 0] <= REGION_X[1]) & (b[:, 1] >= REGION_Y[0]) & (b[:, 1] <= REGION_Y[1])
        ok &= ~in_old
        out[todo[ok]] = xy[ok]
        todo = todo[~ok]
    if len(todo) > 0:
        raise RuntimeError(f"band layout sampling failed for {len(todo)} env(s)")
    return out


def sample_wideext_layout(n: int, device, generator=None) -> torch.Tensor:
    """Per env: band layout with prob. BAND_PROB, otherwise the unchanged wide layout."""
    band = torch.rand(n, device=device, generator=generator) < BAND_PROB
    out = torch.empty(n, len(BLOCKS), 2, device=device)
    if (~band).any():
        out[~band] = sample_wide_layout(int((~band).sum()), device, generator)
    if band.any():
        out[band] = sample_band_layout(int(band.sum()), device, generator)
    return out


def reset_blocks_wideext(env, env_ids: torch.Tensor) -> None:
    """Reset event: same as reset_blocks_wide but with sample_wideext_layout."""
    xy = sample_wideext_layout(len(env_ids), env.device)
    for i, name in enumerate(BLOCKS):
        asset = env.scene[name]
        root = asset.data.default_root_state[env_ids].clone()
        pos = root[:, 0:3].clone()
        pos[:, 0:2] = xy[:, i, :]  # env-local coordinates, as in reset_blocks_wide
        pos = pos + env.scene.env_origins[env_ids]
        asset.write_root_pose_to_sim(torch.cat([pos, root[:, 3:7]], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


@configclass
class ToyBlocksCollectionWideExtEnvCfg(ToyBlocksCollectionWideEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()  # the parent already swapped the course reset for reset_blocks_wide
        swapped = 0
        for name in dir(self.events):
            term = getattr(self.events, name, None)
            if getattr(term, "func", None) is reset_blocks_wide:
                term.func = reset_blocks_wideext
                swapped += 1
        if swapped != 1:
            raise RuntimeError(f"expected exactly one reset_blocks_wide event, found {swapped}")
