"""Reference-free humanoid velocity control, authored for this local project."""

import gymnasium as gym

gym.register(
    id="Humanoid-WASD-v0",
    entry_point="instantmimic.envs.humanoid_wasd.env:HumanoidWasdEnv",
    disable_env_checker=True,
)
