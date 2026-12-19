"""DIAGNOSTIC: colour-temperature sweep on the graded layout's nominal centres. See _ctsweep_common.py."""
import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ctsweep_common import apply_ct_sweep, ta  # noqa: E402


@configclass
class CtSweepGradedEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        apply_ct_sweep(self)  # graded nominal centres: green (3.45,0.82) blue (3.33,0.82) red (3.39,0.72)


# rollout.py loads this file in a process where the graded file also registers its id;
# TASK_ID tells it which of the two ids is this task.
TASK_ID = "Diag-ToyBlocks-CtSweepGraded-v0"
gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv",
             disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}:CtSweepGradedEnvCfg"})
