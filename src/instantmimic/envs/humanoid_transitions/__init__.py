"""Command transitions, variable walking speed and physical braking."""

import gymnasium as gym

gym.register(
    id="Humanoid-Transitions-WASD-v0",
    entry_point="instantmimic.envs.humanoid_transitions.env:TransitionHumanoidEnv",
    disable_env_checker=True,
)
