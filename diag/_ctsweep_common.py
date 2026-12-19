"""Colour-temperature sweep (DIAGNOSTIC -- NOT the graded evaluation). Registers nothing.

Group 10 (G10), 2026-12-17, review round 17 (Codex + Gemini agreed): before adding any colour
augmentation (hue / saturation) to training, measure whether colour temperature alone breaks the
policy. Everything else is held fixed:

  * block positions: the layout's nominal centres, no jitter (pose ranges set to zero);
  * light intensity: fixed at 5250 (middle of the graded 2500-8000);
  * colour temperature: chosen by the counted episode id from CT_SWEEP_K, so episode k always
    gets CT_SWEEP_K[k % 5] (4750 K is the in-range reference; 2000 and 9000 K lie outside both
    the graded range 3000-6500 K and our wide training range 2500-7500 K).

The graded file already uses color_variation=0 and no textures, so intensity and colour temperature
are the only light factors; with both fixed per episode the light is fully determined.
Run each task with R=5 (one episode per temperature). Results are read per episode, not pooled
into a success rate for the report.
"""

import sys
from pathlib import Path

from isaaclab.utils import configclass

from simulator.utils.domain_randomization import _rollout_episode_id, randomize_light

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ta_eval import ta  # noqa: E402  (unmodified graded eval file)

CT_SWEEP_K = (4750.0, 2000.0, 3000.0, 6500.0, 9000.0)
FIXED_INTENSITY = 5250.0


class randomize_light_ct_sweep(randomize_light):
    """randomize_light with both ranges collapsed to one value picked by the episode id."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._count = 0  # fallback when not driven by scripts/rollout.py

    def __call__(self, env, env_ids, intensity_range, color_variation, textures,
                 color_temperature_range=None, ct_list=CT_SWEEP_K, asset_cfg=None):
        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        episode_id = _rollout_episode_id(env, ids[0]) if ids else None
        if episode_id is None:
            episode_id, self._count = self._count, self._count + 1
        ct = float(ct_list[episode_id % len(ct_list)])
        kw = {} if asset_cfg is None else {"asset_cfg": asset_cfg}
        return super().__call__(env, env_ids, (FIXED_INTENSITY, FIXED_INTENSITY), color_variation,
                                textures, (ct, ct), **kw)


def apply_ct_sweep(cfg, positions=None) -> None:
    """Fix the blocks at `positions` (default: the graded nominal centres) and install the sweep."""
    placement = cfg.events.domain_randomize_0
    if placement.func.__name__ != "reset_objects_apart":
        raise RuntimeError(f"expected block placement as event 0, got {placement.func.__name__}")
    names = list(placement.params["pose_ranges"].keys())
    if positions is not None:
        for name, pos in positions.items():
            getattr(cfg.scene, name).init_state.pos = pos
    placement.params["pose_ranges"] = {n: {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)} for n in names}
    light = cfg.events.domain_randomize_1
    if "intensity_range" not in light.params:
        raise RuntimeError("expected the light randomization as event 1")
    light.func = randomize_light_ct_sweep
    light.params = dict(light.params, ct_list=CT_SWEEP_K)
