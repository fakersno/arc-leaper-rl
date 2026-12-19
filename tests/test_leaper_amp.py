"""Unit tests for the lightweight AMP style discriminator and reference generator."""

from pathlib import Path

import gymnasium as gym
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from instantmimic.envs.leaper.amp import (
    AMPStyleModule,
    extract_amp_features,
    generate_arc_reference_transitions,
)


def test_amp_module_scores_reference_higher_than_random():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref = generate_arc_reference_transitions(num_samples=512, device=device)
    assert ref.shape == (512, 54)
    assert torch.isfinite(ref).all()

    amp = AMPStyleModule(ref, lr=1e-3, device=device)
    fake = ref + 1.5 * torch.randn_like(ref)
    for _ in range(30):
        metrics = amp.update(fake, batch_size=128)
    assert metrics["amp_ref_score"] > metrics["amp_pol_score"]

    r_ref = amp.compute_reward(ref[:, :27], ref[:, 27:])
    r_fake = amp.compute_reward(fake[:, :27], fake[:, 27:])
    assert float(r_ref.mean()) > float(r_fake.mean())


def test_extract_amp_features_shape():
    qpos = torch.zeros((4, 19))
    qvel = torch.zeros((4, 18))
    feat = extract_amp_features(qpos, qvel)
    assert feat.shape == (4, 27)


@pytest.mark.cuda
def test_amp_env_rewards_and_host_discriminator_update():
    import instantmimic.envs.leaper  # noqa: F401

    with initialize_config_dir(version_base=None, config_dir=str(Path("config").resolve())):
        cfg = compose(config_name="leaper/joint_native_amp")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 4
    env = gym.make(cfg.task, cfg=cfg.env)
    raw = env.unwrapped
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 400)
        assert float(obs["policy"][:, 49:51].abs().max()) == 0.0  # phase observations masked
        before = [p.detach().clone() for p in raw.amp_module.net.parameters()]
        actions = torch.zeros((4, 12), device=raw.device)
        for _ in range(4):
            obs, reward, terminated, truncated, _ = env.step(actions)
        assert torch.isfinite(reward).all()
        metrics = raw.update_amp_discriminator(batch_size=16, updates=1)
        assert metrics is not None and "amp_loss" in metrics
        after = list(raw.amp_module.net.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, after))
    finally:
        env.close()
