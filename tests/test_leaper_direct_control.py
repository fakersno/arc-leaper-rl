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
