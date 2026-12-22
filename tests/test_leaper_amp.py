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

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("config").resolve())
    ):
        cfg = compose(config_name="leaper/joint_native_amp")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 4
    env = gym.make(cfg.task, cfg=cfg.env)
    raw = env.unwrapped
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 400)
        assert (
            float(obs["policy"][:, 49:51].abs().max()) == 0.0
        )  # phase observations masked
        before = [p.detach().clone() for p in raw.amp_module.net.parameters()]
        actions = torch.zeros((4, 12), device=raw.device)
        for _ in range(4):
            obs, reward, terminated, truncated, _ = env.step(actions)
        assert torch.isfinite(reward).all()
        metrics = raw.update_amp_discriminator(batch_size=16, updates=1)
        assert metrics is not None and "amp_loss" in metrics
        after = list(raw.amp_module.net.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
    finally:
        env.close()


def _physical_bank():
    bank = torch.randn((7, 64, 74), generator=torch.Generator().manual_seed(7))
    bank[:, :, [36, 73]] = torch.arange(7, dtype=torch.float32)[:, None, None]
    return bank


def test_physical_amp_command_groups_and_validation():
    from instantmimic.envs.leaper.amp import motion_group
    from scripts.build_leaper_amp import COMMANDS

    commands = torch.tensor([[speed, 0.0, yaw] for speed, yaw in COMMANDS])
    assert motion_group(commands).tolist() == list(range(7))
    bank = _physical_bank()
    module = AMPStyleModule(bank, device="cpu")
    assert module.group_size == 64
    # Sampling only reverse should draw only reverse reference transitions.
    inputs = []
    hook = module.net.register_forward_pre_hook(
        lambda _, args: inputs.append(args[0].detach())
    )
    with torch.no_grad():
        module.update(bank[0], batch_size=32)
    hook.remove()
    assert torch.equal(inputs[0][:, -1], inputs[1][:, -1])
    bank[0, 0, -1] = 1
    with pytest.raises(ValueError, match="Invalid physical"):
        AMPStyleModule(bank, device="cpu")


@pytest.mark.cuda
def test_physical_amp_history_and_command_mask(tmp_path):
    import instantmimic.envs.leaper  # noqa: F401

    bank = tmp_path / "bank.pt"
    torch.save(_physical_bank(), bank)
    with initialize_config_dir(
        version_base=None, config_dir=str(Path("config").resolve())
    ):
        cfg = compose(config_name="leaper/joint_native_amp_physical")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 4
        cfg.env.amp_bank = str(bank)
    env = gym.make(cfg.task, cfg=cfg.env)
    raw = env.unwrapped
    try:
        env.reset()
        raw._amp_cursor.zero_()
        actions = torch.zeros((4, 12), device=raw.device)
        for speed in (1.5, 1.5, 3.5, 3.5):
            raw.set_command(speed)
            obs, reward, _, _, _ = env.step(actions)
            assert torch.isfinite(reward).all()
        assert obs["policy"].shape == (4, 400)
        assert raw._amp_hist.shape == (24, 4, 74)
        assert raw._amp_hist_valid[:4].all(1).tolist() == [False, True, False, True]
        assert raw._amp_hist[:4, 0, -1].tolist() == [2, 2, 4, 4]
        assert raw.update_amp_discriminator(batch_size=8, updates=1) is not None
    finally:
        env.close()


def test_reflected_physical_frame_preserves_contact_and_turn_class():
    from instantmimic.envs.leaper.amp import reflect_bank

    original = _physical_bank()
    flipped = reflect_bank(original)
    assert torch.equal(flipped[..., 32], original[..., 33])
    assert torch.equal(flipped[..., 0], -original[..., 3])
    assert torch.equal(flipped[..., 73], original[..., 73])
    assert torch.equal(flipped[..., 37 + 26], -original[..., 37 + 26])
    assert torch.equal(reflect_bank(flipped), original)


def test_direct_charge_gains_match_training_anchors():
    from instantmimic.envs.leaper.arc_mechanical import apply_charge_head

    cmd = torch.tensor(
        [
            [5.4, 0, 0],
            [4.35, 0, 0.72],
            [4.35, 0, -0.72],
            [2.2, 0, 0],
            [2.2, 0, 0.9],
            [2.2, 0, -0.9],
            [0, 0, 0],
            [-1.8, 0, 0],
        ]
    )
    actions = torch.randn(8, 12)
    head = torch.randn(8, 24)
    expected = actions * (1 + head[:, :12]) + head[:, 12:]
    torch.testing.assert_close(apply_charge_head(actions, cmd, head), expected)


def test_stance_row_only_at_rest_preserves_braking_and_pivot():
    from instantmimic.envs.leaper.arc_mechanical import apply_charge_head

    cmd = torch.tensor([[0.,0.,0.],[0.,0.,0.],[0.,0.,-1.2],[5.4,0.,0.]])
    smooth = cmd.clone()
    smooth[1,0] = 2.0
    head = torch.randn(9,48)
    actions = torch.randn(4,12)
    phase = torch.randn(4,2)
    result = apply_charge_head(actions, cmd, head, phase, smooth)
    original = apply_charge_head(actions, cmd, head[:8], phase)
    torch.testing.assert_close(result[1:],original[1:])
    gain,bias,sin,cos = head[8].chunk(4)
    torch.testing.assert_close(result[0], actions[0]*(1+gain)+bias+sin*phase[0,0]+cos*phase[0,1])


def test_support_feedback_only_for_overdue_moving_legs():
    from instantmimic.envs.leaper.arc_mechanical import apply_support_feedback

    actions = torch.ones(2, 12)
    cmd = torch.tensor([[2.2, 0., 0.], [0., 0., 0.]])
    air = torch.tensor([[0., .18, .43, .12]]).repeat(2, 1)
    weights = torch.tensor([-.2, .35, -.1])
    expected = actions.clone()
    expected[0, 6:9] += weights
    torch.testing.assert_close(apply_support_feedback(actions, cmd, air, weights), expected)


def test_rest_feedback_preserves_running_and_level_stance():
    from instantmimic.envs.leaper.arc_mechanical import apply_rest_feedback

    obs = torch.zeros(3, 144)
    obs[1:, 96] = .4
    cmd = torch.zeros(3, 3)
    cmd[2, 0] = 5.4
    actions = torch.zeros(3, 12)
    out = apply_rest_feedback(actions, obs, cmd, cmd, torch.ones(6))
    assert out[1, 1] > 0
    assert not out[[0, 2]].any()
    assert not out[:, ::3].any()


def test_side_slope_support_interpolates_without_reversing():
    from instantmimic.envs.leaper.arc_mechanical import interpolate_charge_rows

    cmd = torch.tensor([[5.4, 0., 0.], [4.35, 0., -.72], [2.2, 0., .9]])
    weights = torch.randn(8, 3)
    torch.testing.assert_close(interpolate_charge_rows(cmd, weights), weights[[0, 2, 4]])
