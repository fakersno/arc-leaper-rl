from pathlib import Path

import gymnasium as gym
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import instantmimic.envs.leaper  # noqa: F401


@pytest.mark.cuda
@pytest.mark.parametrize("profile", ["arc_beast", "pursuit"])
def test_arc_mechanical_env_contract(profile):
    config_dir = str(Path("config").resolve())
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=f"leaper/{profile}")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 2
        cfg.env.pounce_prob = 0.0
    env = gym.make(cfg.task, cfg=cfg.env, render_mode=None)
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (2, 144)
        raw = env.unwrapped
        assert raw.servo_observe is True
        raw.set_command(forward=1.5, yaw=0.0, lateral=0.0)
        action = torch.zeros((2, 12), device=raw.device)
        for _ in range(10):
            obs, reward, terminated, truncated, _ = env.step(action)
        assert torch.isfinite(obs["policy"]).all()
        assert torch.isfinite(reward).all()
        # Verify servo_pos is reflected in obs[51:63]
        assert torch.allclose(obs["policy"][:, 51:63], raw.servo_pos, atol=1e-5)

        # Verify idle lock zeroes swing when command is zero
        raw.set_command(forward=0.0, yaw=0.0, lateral=0.0)
        raw.smooth_commands.zero_()
        for _ in range(5):
            obs, reward, *_ = env.step(action)
        assert torch.allclose(raw.swing, torch.zeros_like(raw.swing), atol=1e-6)
    finally:
        env.close()
