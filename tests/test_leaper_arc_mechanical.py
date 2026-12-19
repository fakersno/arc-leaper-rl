from pathlib import Path

import gymnasium as gym
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import instantmimic.envs.leaper  # noqa: F401


@pytest.mark.cuda
@pytest.mark.parametrize(
    "profile",
    ["arc_beast", "pursuit", "cloud", "indoor", "feral", "feral_field", "rough"],
)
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
        assert obs["policy"].shape == (2, cfg.env.observation_space)
        raw = env.unwrapped
        assert raw.servo_observe is True
        if profile.startswith("feral") or profile == "rough":
            assert raw.model.joint("fl_knee").range[0] == pytest.approx(-1.6)
            assert raw.model.actuator("fl_knee").ctrlrange[0] == pytest.approx(-1.6)
            assert raw.cloud_cache is not None
        if profile == "indoor":
            raw.set_spawn(3, 0, 0)
            obs, _ = env.reset()
        raw.set_command(forward=1.5, yaw=0.0, lateral=0.0)
        action = torch.zeros((2, 12), device=raw.device)
        for _ in range(10):
            obs, reward, terminated, truncated, _ = env.step(action)
        assert torch.isfinite(obs["policy"]).all()
        assert torch.isfinite(reward).all()
        if profile == "indoor":
            hits = raw.cloud_cache[0]
            hits = hits[hits[:, 3] > 0]
            assert torch.any((hits[:, 2] - 8).abs() < 0.01)
            assert torch.any((hits[:, 1].abs() - 3.2).abs() < 0.01)
            assert torch.any((hits[:, 2] - 4).abs() < 0.01)
        if profile in ("cloud", "indoor"):
            points = obs["policy"][:, 144:].reshape(2, 64, 4)
            assert (points[..., 3].sum(1) > 0).all()
            assert torch.all(points[..., :3].norm(dim=-1) <= 8.001)
            assert (raw.cloud_cache[..., 3].sum(1) > 32).all()
            env.reset()
            assert (raw.cloud_cache[..., 3].sum(1) <= 32).all()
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


def test_pointnet_residual_and_permutation():
    from instantmimic.rl.models.actor_critic import CloudFusion

    fusion = CloudFusion()
    x = torch.randn(3, 400)
    torch.testing.assert_close(fusion(x), x[:, :144])
    with torch.no_grad():
        fusion.delta.weight.normal_(std=0.1)
    shuffled = x.clone()
    shuffled[:, 144:] = x[:, 144:].reshape(3, 64, 4).flip(1).flatten(1)
    torch.testing.assert_close(fusion(x), fusion(shuffled))
    fusion(x).square().mean().backward()
    assert fusion.points[0].weight.grad.norm() > 0


def test_cloud_warm_start_preserves_actor():
    from instantmimic.rl.models.actor_critic import ActorCritic

    kwargs = dict(
        act_dim=12, separate=True, layers=(32, 16), parameter_initialization="rsl_rl"
    )
    old = ActorCritic(obs_dim=144, **kwargs)
    new = ActorCritic(obs_dim=400, point_cloud=True, **kwargs)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and all(".cloud." in k for k in missing)
    x = torch.randn(4, 400)
    torch.testing.assert_close(new.actor_trunk(x), old.actor_trunk(x[:, :144]))
    torch.testing.assert_close(new.trunk(x), old.trunk(x[:, :144]))
