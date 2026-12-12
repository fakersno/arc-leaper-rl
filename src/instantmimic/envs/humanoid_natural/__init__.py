"""Motion-assisted, command-conditioned physical humanoid locomotion."""

import gymnasium as gym

gym.register(
    id="Humanoid-Natural-WASD-v0",
    entry_point="instantmimic.envs.humanoid_natural.env:NaturalHumanoidEnv",
    disable_env_checker=True,
)
