"""Articulated Leaper locomotion task, independently reconstructed from reference."""

import gymnasium as gym

gym.register(
    id="Leaper-Walk-v0",
    entry_point="instantmimic.envs.leaper.env:LeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-Run-v0",
    entry_point="instantmimic.envs.leaper.run_env:RunningLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-Terrain-v0",
    entry_point="instantmimic.envs.leaper.terrain_env:TerrainLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-Extreme-v0",
    entry_point="instantmimic.envs.leaper.extreme_env:ExtremeLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-ExtremeSlope-v0",
    entry_point="instantmimic.envs.leaper.extreme_v2:ExtremeSlopeLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-ExtremeSlopeFeedback-v0",
    entry_point="instantmimic.envs.leaper.extreme_v3:ExtremeSlopeFeedbackLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-ExtremeSlopeFeedbackWalkRun-v0",
    entry_point="instantmimic.envs.leaper.extreme_v5:ExtremeWalkRunLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-ExtremeSlopeFeedbackNatural-v0",
    entry_point="instantmimic.envs.leaper.natural:NaturalLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-FeedbackModerate-v0",
    entry_point="instantmimic.envs.leaper.moderate:ModerateLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-FeedbackEasy-v0",
    entry_point="instantmimic.envs.leaper.moderate:EasyLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-Mechanical-v0",
    entry_point="instantmimic.envs.leaper.mechanical:MechanicalLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-FeedbackEasySteering-v0",
    entry_point="instantmimic.envs.leaper.moderate:SteeringLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-MechanicalTurn-v0",
    entry_point="instantmimic.envs.leaper.mechanical:MechanicalTurnEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-ArcMechanical-v0",
    entry_point="instantmimic.envs.leaper.arc_mechanical:ArcMechanicalLeaperEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-ArcMechanicalTurn-v0",
    entry_point="instantmimic.envs.leaper.arc_mechanical:ArcMechanicalTurnEnv",
    disable_env_checker=True,
)

gym.register(
    id="Leaper-TripodRL-v0",
    entry_point="instantmimic.envs.leaper.tripod_rl:TripodRLEnv",
    disable_env_checker=True,
)
