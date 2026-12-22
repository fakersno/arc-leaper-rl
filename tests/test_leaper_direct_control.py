"""(cuda) Annealed direct-control contract: residual at progress 0, direct joint targets at 1."""

from pathlib import Path

import gymnasium as gym
import pytest
import torch
import warp as wp
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import instantmimic.envs.leaper  # noqa: F401
from instantmimic.envs.leaper.arc_mechanical import neutral_pose


def test_direct11_is_standalone():
    with initialize_config_dir(version_base=None, config_dir=str(Path("config").resolve())):
        cfg = compose(config_name="leaper/direct11")
    assert not cfg.trainer.get("initialization")
    assert cfg.env.direct_control
    assert not cfg.env.get("posture_model")
    assert not cfg.env.amp_weight and not cfg.env.direct_teacher_weight
    assert cfg.env.direct_anneal_start <= -cfg.env.direct_anneal_steps
    assert cfg.env.foot_load_weight > 0


def test_load_reward_distinguishes_hover_from_support():
    from instantmimic.envs.leaper.foot_load import support_history

    wp.init()
    load = torch.full((3, 4), 50.0)
    load[1, 1] = 0.0
    load[2, 1] = 1.0
    age = torch.zeros_like(load)
    reward = torch.zeros(3)
    swing = torch.zeros_like(load)
    command = torch.tensor([[2.2, 0.0, 0.0]] * 3)
    for _ in range(16):
        reward.zero_()
        wp.launch(support_history, 3, device="cpu", inputs=[
            wp.from_torch(load), wp.from_torch(swing), wp.from_torch(command),
            1 / 30, 1.0, wp.from_torch(age), wp.from_torch(reward),
        ])
    assert reward[0] > reward[1] + 1
    assert reward[1] == reward[2]
    assert age[1, 1] > 0.5 and age[0].sum() == 0


@pytest.mark.cuda
def test_direct11_starts_direct_and_resets_only_selected_feet():
    with initialize_config_dir(version_base=None, config_dir=str(Path("config").resolve())):
        cfg = compose(config_name="leaper/direct11")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 2
        cfg.env.sim.mjcf_path = "data/leaper/terrain/live_flat.xml"
        cfg.env.action_gain_range = 0.0
    env = gym.make(cfg.task, cfg=cfg.env)
    try:
        env.reset()
        raw = env.unwrapped
        raw.set_command(2.2, 0.0)
        actions = torch.full_like(raw.actions, 0.1)
        env.step(actions)
        neutral = actions.new_tensor(neutral_pose(raw.stride))
        torch.testing.assert_close(
            wp.to_torch(raw._servo_desired), neutral + cfg.env.direct_scale_to * actions
        )
        assert raw.posture_model is None and raw.amp_module is None
        age = raw.foot_load_reward.age
        age.fill_(0.4)
        raw._reset_idx(torch.tensor([True, False], device=raw.device))
        assert not age[0].any()
        torch.testing.assert_close(age[1], torch.full_like(age[1], 0.4))
    finally:
        env.close()


def _env(anneal_start: int, anneal_span: int, teacher: float = 0.0):
    with initialize_config_dir(version_base=None, config_dir=str(Path("config").resolve())):
        cfg = compose(config_name="leaper/joint_native")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 2
        cfg.env.pounce_prob = 0.0
        cfg.env.direct_anneal_start = anneal_start
        cfg.env.direct_anneal_steps = anneal_span
        cfg.env.direct_teacher_weight = teacher
    return gym.make(cfg.task, cfg=cfg.env)


@pytest.mark.cuda
def test_direct_control_endpoints():
    action = torch.full((2, 12), 0.25, device="cuda")
    env = _env(0, 10**9)
    raw = env.unwrapped
    try:
        env.reset()
        env.step(action)
        target = wp.to_torch(raw._target)
        desired = wp.to_torch(raw._servo_desired)
        assert raw.direct_control
        assert torch.allclose(desired, target + 0.35 * action, atol=1e-6)
    finally:
        env.close()

    env = _env(-100, 1)
    raw = env.unwrapped
    try:
        env.reset()
        neutral = torch.tensor(neutral_pose(raw.stride), device="cuda")
        env.step(action)
        desired = wp.to_torch(raw._servo_desired)
        assert torch.allclose(desired, neutral + 0.80 * action, atol=1e-6)
    finally:
        env.close()


@pytest.mark.cuda
def test_neutral_pose_stands_without_reference():
    env = _env(-100, 1)
    raw = env.unwrapped
    try:
        env.reset()
        neutral = torch.tensor(neutral_pose(raw.stride), device="cuda")
        zeros = torch.zeros((2, 12), device="cuda")
        for _ in range(30):
            _, _, terminated, _, _ = env.step(zeros)
        assert not terminated.any()
        assert (raw.qpos[:, 7:19] - neutral).abs().max() < 0.08
        up = 2 * (raw.qpos[:, 3].square() + raw.qpos[:, 6].square()) - 1
        assert up.min() > 0.95
    finally:
        env.close()


def test_armour_contact_masks_and_fold_limit():
    import mujoco as mj
    from instantmimic.envs.leaper.arc_mechanical import add_armour_contacts

    spec = mj.MjSpec.from_file("data/leaper/terrain/live_flat.xml")
    model = add_armour_contacts(spec).compile()
    data = mj.MjData(model)
    data.qpos[2] = 9
    data.qpos[7:] = neutral_pose(0.65)
    mj.mj_forward(model, data)
    assert data.ncon == 0
    assert model.joint("fl_knee").range[1] == pytest.approx(0.68)
    for leg in ("fl", "fr", "rl", "rr"):
        guard = model.geom(f"{leg}_lower_armour_guard")
        assert guard.contype[0] & model.geom("fr_upper_armour_guard").conaffinity[0]
        assert not (guard.contype[0] & model.geom("terrain_surface").conaffinity[0])
    data.qpos[7:10] = [0, 0.8, 0.65]
    mj.mj_forward(model, data)
    assert any({model.geom(g).name for g in c.geom} ==
               {"core_collision", "fl_lower_armour_guard"} for c in data.contact)


def test_posture_net_clock_period_and_joint_shape():
    from instantmimic.envs.leaper.posture import posture_inputs, posture_net

    inputs = posture_inputs(torch.tensor([0., 1.]), torch.zeros(2, 3), torch.zeros(2, 81))
    assert inputs.shape == (2, 90)
    torch.testing.assert_close(inputs[0], inputs[1])
    assert posture_net()(inputs).shape == (2, 12)


@pytest.mark.cuda
def test_learned_posture_does_not_drive_servos_from_ik():
    with initialize_config_dir(version_base=None, config_dir=str(Path("config").resolve())):
        cfg = compose(config_name="leaper/amp_posture")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 2
        cfg.env.amp_weight = 0.0
        cfg.env.push_prob = 0.0
    env = gym.make(cfg.task, cfg=cfg.env)
    try:
        env.reset()
        raw = env.unwrapped
        raw.set_command(2.2, 0.0)
        action = torch.full_like(raw.actions, 0.1)
        raw._pre_physics_step(action)
        raw.targets.fill_(float("nan"))
        raw._apply_action()
        desired = wp.to_torch(raw._servo_desired)
        torch.testing.assert_close(desired, raw.posture_target + raw.posture_scale * action)
        assert torch.isfinite(desired).all()
    finally:
        env.close()
