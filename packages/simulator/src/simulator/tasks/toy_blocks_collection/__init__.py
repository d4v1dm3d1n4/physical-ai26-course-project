import gymnasium as gym


# Course default collection task. Our dataset toy_v1 (54 demos) was collected with it.
# Its block start positions and lighting do NOT match the graded evaluation
# (eval/toy_blocks_collection_eval.py) -- see the EvalAligned task below.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_env_cfg:ToyBlocksCollectionEnvCfg",
    },
)

# G10 addition: same task with every randomized factor (block start positions and
# jitter, light intensity and colour temperature, instruction wording weights) copied
# from the graded evaluation file. Our dataset toy_aligned_v1 (60 demos) was collected
# with it. scripts/datagen/generate.py finds the scripted state machine for this id by
# stripping "-EvalAligned" (see main() there), so no new state machine is needed.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-EvalAligned-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_eval_aligned_env_cfg:ToyBlocksCollectionEvalAlignedEnvCfg",
    },
)

# G10 addition (2026-12-16): EvalAligned with the green block only in the far upper corner of its graded
# range (where act_toy_merged_200k misses its first grasp). generate.py strips "-EvalAlignedEdge" and uses
# the course state machine. See ToyBlocksCollectionEvalAlignedEdgeEnvCfg.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-EvalAlignedEdge-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_eval_aligned_env_cfg:ToyBlocksCollectionEvalAlignedEdgeEnvCfg",
    },
)

gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-Fixed-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_fixed_env_cfg:ToyBlocksCollectionFixedEnvCfg",
    },
)

# G10 addition (2026-12-12): wide randomization for the dataset toy_wide_v1 -- each block placed
# independently over a region covering the default and the graded layouts (held-out "Layout C"
# excluded), wider lighting, 0.5/0.5 wording. See toy_blocks_collection_wide_env_cfg.py.
# scripts/datagen/generate.py maps this id to the customized state machine
# (datagen/state_machine/toy_blocks_collection_wide.py), not the course one.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-Wide-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_wide_env_cfg:ToyBlocksCollectionWideEnvCfg",
    },
)

# G10 addition (2026-12-16, review round 15): the wide task with a slightly extended block region
# (x 3.20-3.55, y 0.69-1.00); half of the episodes force one block into the new band.
# See toy_blocks_collection_wideext_env_cfg.py; generate.py maps it to the wide state machine.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-WideExt-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_wideext_env_cfg:ToyBlocksCollectionWideExtEnvCfg",
    },
)

# G10 addition (2026-12-18, review round 17b): extended wide region WITHOUT the Layout C hole, optional
# focus share near development-set failures. Data for the private-leaderboard model only (toy_mw_v4).
# See toy_blocks_collection_widefull_env_cfg.py; generate.py maps it to the wide state machine.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-WideFull-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_widefull_env_cfg:ToyBlocksCollectionWideFullEnvCfg",
    },
)

# G10 addition (2026-12-13): held-out Layout C, ONLY to check that the course state machine can
# solve it (generate.py strips "-LayoutCCheck" and uses the course state machine). Never training data.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-LayoutCCheck-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_wide_env_cfg:ToyBlocksCollectionLayoutCCheckEnvCfg",
    },
)
