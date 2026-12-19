"""Tests for unassisted 9-joint GPU TripodRLEnv (zero external root wrench)."""

from pathlib import Path

import pytest
import torch
import warp as wp
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from instantmimic.envs.leaper.tripod_rl import TripodRLEnv, build_tripod_mjcf


def test_build_tripod_mjcf(tmp_path):
    out = build_tripod_mjcf(Path("data/leaper/leaper.xml"), tmp_path / "tripod_fl.xml", "fl")
    text = out.read_text(encoding="utf-8")
    assert 'name="fl_hip"' not in text
    assert 'joint="fl_' not in text
    assert 'name="fr_hip"' in text


@pytest.mark.cuda
def test_tripod_rl_env_runs_with_zero_external_wrench():
    cfg_dir = str(Path("config").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="leaper/tripod_rl")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 4
    env = TripodRLEnv(cfg.env)
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 40)
        actions = torch.zeros((4, 9), device=env.device)
        for _ in range(5):
            obs, reward, terminated, truncated, _ = env.step(actions)
            assert obs["policy"].shape == (4, 40)
            assert reward.shape == (4,)
            assert torch.allclose(
                wp.to_torch(env.mjw_data.qfrc_applied),
                torch.zeros((4, 15), device=env.device),
            )
    finally:
        env.close()
