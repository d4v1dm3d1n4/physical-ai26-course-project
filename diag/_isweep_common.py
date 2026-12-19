"""Light-intensity sweep (DIAGNOSTIC -- NOT the graded evaluation). Registers nothing.

Group 10 (G10), 2026-12-18: copy of _ctsweep_common.py with the roles of the two light factors
swapped. Before widening the brightness augmentation for the v4 runs, measure whether light
intensity alone breaks the policy (rule fixed before running: >=2 failures among the 8
non-reference episodes of the two layouts -> widen brightness jitter in v4). Held fixed:

  * block positions: the layout's nominal centres, no jitter (pose ranges set to zero);
  * colour temperature: fixed at 4750 K (middle of the graded 3000-6500 K);
  * light intensity: chosen by the counted episode id from IN_SWEEP, so episode k always gets
    IN_SWEEP[k % 5] (5250 is the in-range reference; 2500 and 8000 are the graded ends; 1500 and
    11000 lie outside both the graded range and our wide training range 2000-9000).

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

IN_SWEEP = (5250.0, 2500.0, 8000.0, 1500.0, 11000.0)
FIXED_CT = 4750.0


class randomize_light_in_sweep(randomize_light):
    """randomize_light with both ranges collapsed to one value picked by the episode id."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._count = 0  # fallback when not driven by scripts/rollout.py

    def __call__(self, env, env_ids, intensity_range, color_variation, textures,
                 color_temperature_range=None, in_list=IN_SWEEP, asset_cfg=None):
        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        episode_id = _rollout_episode_id(env, ids[0]) if ids else None
        if episode_id is None:
            episode_id, self._count = self._count, self._count + 1
        it = float(in_list[episode_id % len(in_list)])
        kw = {} if asset_cfg is None else {"asset_cfg": asset_cfg}
        return super().__call__(env, env_ids, (it, it), color_variation,
                                textures, (FIXED_CT, FIXED_CT), **kw)


def apply_in_sweep(cfg, positions=None) -> None:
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
    light.func = randomize_light_in_sweep
    light.params = dict(light.params, in_list=IN_SWEEP)
