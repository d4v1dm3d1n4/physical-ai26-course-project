"""DIAGNOSTIC: light-intensity sweep on the course default collection layout (Layout A) centres.
See _isweep_common.py; positions copied from toy_blocks_defaultpos_eval.py."""
import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _isweep_common import apply_in_sweep, ta  # noqa: E402

DEFAULT_COLLECTION_POS = {"green_block": (3.25, 0.95, 0.45), "blue_block": (3.4, 0.8, 0.45), "red_block": (3.5, 0.9, 0.45)}


@configclass
class ISweepDefaultEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        apply_in_sweep(self, DEFAULT_COLLECTION_POS)


# rollout.py loads this file in a process where the graded file also registers its id;
# TASK_ID tells it which of the two ids is this task.
TASK_ID = "Diag-ToyBlocks-ISweepDefault-v0"
gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv",
             disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}:ISweepDefaultEnvCfg"})
