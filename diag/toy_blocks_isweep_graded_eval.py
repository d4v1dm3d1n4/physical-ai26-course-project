"""DIAGNOSTIC: light-intensity sweep on the graded layout's nominal centres. See _isweep_common.py."""
import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _isweep_common import apply_in_sweep, ta  # noqa: E402


@configclass
class ISweepGradedEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        apply_in_sweep(self)  # graded nominal centres: green (3.45,0.82) blue (3.33,0.82) red (3.39,0.72)


# rollout.py loads this file in a process where the graded file also registers its id;
# TASK_ID tells it which of the two ids is this task.
TASK_ID = "Diag-ToyBlocks-ISweepGraded-v0"
gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv",
             disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}:ISweepGradedEnvCfg"})
