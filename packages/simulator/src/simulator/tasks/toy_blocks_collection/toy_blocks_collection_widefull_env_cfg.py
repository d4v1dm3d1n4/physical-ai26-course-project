"""G10 addition (2026-12-18, review round 17b): WIDE task over the extended region WITHOUT the Layout C hole.

Why
---
Data for the private-leaderboard model only (toy_mw_v4). Every earlier wide dataset excluded a +-4 cm box
around each block's held-out "Layout C" point so that Layout C could be used as an unseen test for the
report. The report model (M_lock = B_s2000_c160) was fixed on 12/18 before this data existed, so the
model trained on this data is never evaluated on Layout C for the report, and keeping the hole would
only leave the private model blind in ~19% of the joint start positions (review round 17b, Gemini;
the user chose this plan on 12/17).

Rule (per env, per episode)
---------------------------
  * with prob. 1 - FOCUS_PROB: all three blocks ~ U(EXT_X x EXT_Y) = (3.20, 3.55) x (0.69, 1.00)
    (the same rectangle as WideExt, already shown reachable by the wide state machine);
  * with prob. FOCUS_PROB (only if a focus file is given): one focus point is drawn from the file and its
    block is placed uniformly within +-FOCUS_HALF of that point; the other two blocks stay uniform.
    The focus file lists start positions where the v3 models failed on the development set, so 30% of the
    new demonstrations land where the policy is weakest. Without a file every episode is uniform.
  * kept from the wide task: pairs >= 0.085 m apart and every block >= 0.24 m from the box centre.
  * dropped: the Layout C exclusion.

Focus file: path in the environment variable G10_WIDEFULL_FOCUS, JSON list of
  {"block": "green_block", "xy": [x, y]}.
Lighting and wording are inherited unchanged from ToyBlocksCollectionWideEnvCfg (the 12/17 colour-temperature
sweep passed 10/10, so the light range is not widened). The wide task file and the frozen dev-wide evaluation
are NOT modified; this file only imports from them.
"""

import json
import os

import torch
from isaaclab.utils import configclass

from .toy_blocks_collection_wide_env_cfg import (
    BLOCKS,
    BOX_XY,
    MAX_TRIES,
    MIN_BOX_DIST,
    MIN_PAIR_DIST,
    ToyBlocksCollectionWideEnvCfg,
    reset_blocks_wide,
)

EXT_X = (3.20, 3.55)
EXT_Y = (0.69, 1.00)
FOCUS_PROB = 0.3
FOCUS_HALF = 0.03
FOCUS_ENV = "G10_WIDEFULL_FOCUS"
# 2026-12-19, v5 collection (review round 19): all 19 default-layout failures of our two best policies (dev set, not
# held-out) had 0 blocks in the box: the first pick of the green block fails at its default start. Only ~9% of uniform
# wide layouts put green there, so a share of resets can use the course's default collection layout instead.
# Both shares come from the environment; unset -> FOCUS_PROB as before and no default layouts (the v4 behaviour).
FOCUS_PROB_ENV = "G10_WIDEFULL_FOCUS_PROB"
DEFAULT_PROB_ENV = "G10_WIDEFULL_DEFAULT_PROB"
DEFAULT_CENTERS = {"green_block": (3.25, 0.95), "blue_block": (3.40, 0.80), "red_block": (3.50, 0.90)}
DEFAULT_HALF = 0.05  # same +-5 cm as toy_blocks_collection_env_cfg.object_pose_ranges


def _load_focus(device):
    path = os.environ.get(FOCUS_ENV)
    if not path:
        return None
    items = json.load(open(path))
    if not items:
        return None
    idx = torch.tensor([BLOCKS.index(it["block"]) for it in items], device=device)
    xy = torch.tensor([it["xy"] for it in items], dtype=torch.float32, device=device)
    if ((xy[:, 0] < EXT_X[0]) | (xy[:, 0] > EXT_X[1]) | (xy[:, 1] < EXT_Y[0]) | (xy[:, 1] > EXT_Y[1])).any():
        raise ValueError("focus points must lie inside the extended region")
    return idx, xy


def sample_widefull_layout(n: int, device, generator=None, focus=None, focus_prob=FOCUS_PROB,
                           default_prob=0.0) -> torch.Tensor:
    """(n, 3, 2) world-xy over the extended region, no Layout C exclusion, optional focus and default-layout shares.

    The layout kind is drawn once per env and kept while its positions are re-drawn, so the shares are exact.
    """
    lo = torch.tensor([EXT_X[0], EXT_Y[0]], device=device)
    hi = torch.tensor([EXT_X[1], EXT_Y[1]], device=device)
    box = torch.tensor(BOX_XY, device=device)
    use_focus = torch.zeros(n, dtype=torch.bool, device=device)
    pick = torch.zeros(n, dtype=torch.long, device=device)
    if focus is not None:
        use_focus = torch.rand(n, device=device, generator=generator) < focus_prob
        pick = torch.randint(len(focus[0]), (n,), device=device, generator=generator)
    use_default = torch.zeros(n, dtype=torch.bool, device=device)
    if default_prob > 0.0:
        # drawn independently and taking precedence; focus_prob is rescaled below so its overall share stays focus_prob
        use_default = torch.rand(n, device=device, generator=generator) < default_prob
        if focus is not None:
            use_focus = torch.rand(n, device=device, generator=generator) < focus_prob / (1.0 - default_prob)
            use_focus &= ~use_default
        centers = torch.tensor([DEFAULT_CENTERS[b] for b in BLOCKS], device=device)
    out = torch.empty(n, len(BLOCKS), 2, device=device)
    todo = torch.arange(n, device=device)
    for _ in range(MAX_TRIES):
        if len(todo) == 0:
            break
        k = len(todo)
        xy = lo + (hi - lo) * torch.rand(k, len(BLOCKS), 2, device=device, generator=generator)
        if focus is not None:
            f = use_focus[todo]
            if f.any():
                rows = torch.nonzero(f).squeeze(1)
                b = focus[0][pick[todo][rows]]
                c = focus[1][pick[todo][rows]]
                jit = (torch.rand(len(rows), 2, device=device, generator=generator) * 2 - 1) * FOCUS_HALF
                xy[rows, b] = torch.maximum(torch.minimum(c + jit, hi), lo)
        if default_prob > 0.0 and use_default[todo].any():
            rows = torch.nonzero(use_default[todo]).squeeze(1)
            jit = (torch.rand(len(rows), len(BLOCKS), 2, device=device, generator=generator) * 2 - 1) * DEFAULT_HALF
            xy[rows] = torch.maximum(torch.minimum(centers + jit, hi), lo)
        d = torch.cdist(xy, xy) + torch.eye(len(BLOCKS), device=device) * 1.0
        ok = (d >= MIN_PAIR_DIST).flatten(1).all(dim=1)
        ok &= ((xy - box).norm(dim=-1) >= MIN_BOX_DIST).all(dim=1)
        out[todo[ok]] = xy[ok]
        todo = todo[~ok]
    if len(todo) > 0:
        raise RuntimeError(f"widefull layout sampling failed for {len(todo)} env(s)")
    return out


def reset_blocks_widefull(env, env_ids: torch.Tensor) -> None:
    """Reset event: same as reset_blocks_wide but with sample_widefull_layout."""
    if not hasattr(env, "_g10_widefull_focus"):
        env._g10_widefull_focus = _load_focus(env.device)
        env._g10_widefull_probs = (float(os.environ.get(FOCUS_PROB_ENV, FOCUS_PROB)),
                                   float(os.environ.get(DEFAULT_PROB_ENV, 0.0)))
        if not (0.0 <= sum(env._g10_widefull_probs) < 1.0):
            raise ValueError(f"focus + default shares must be in [0, 1), got {env._g10_widefull_probs}")
        print(f"[WideFull] focus share {env._g10_widefull_probs[0]}, default-layout share {env._g10_widefull_probs[1]}",
              flush=True)
    xy = sample_widefull_layout(len(env_ids), env.device, focus=env._g10_widefull_focus,
                                focus_prob=env._g10_widefull_probs[0], default_prob=env._g10_widefull_probs[1])
    for i, name in enumerate(BLOCKS):
        asset = env.scene[name]
        root = asset.data.default_root_state[env_ids].clone()
        pos = root[:, 0:3].clone()
        pos[:, 0:2] = xy[:, i, :]  # env-local coordinates, as in reset_blocks_wide
        pos = pos + env.scene.env_origins[env_ids]
        asset.write_root_pose_to_sim(torch.cat([pos, root[:, 3:7]], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


@configclass
class ToyBlocksCollectionWideFullEnvCfg(ToyBlocksCollectionWideEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()  # the parent already swapped the course reset for reset_blocks_wide
        swapped = 0
        for name in dir(self.events):
            term = getattr(self.events, name, None)
            if getattr(term, "func", None) is reset_blocks_wide:
                term.func = reset_blocks_widefull
                swapped += 1
        if swapped != 1:
            raise RuntimeError(f"expected exactly one reset_blocks_wide event, found {swapped}")
