import numpy as np
import pytest
import warp as wp

from instantmimic.envs.humanoid_natural import kernels as k


@pytest.mark.cuda
def test_reference_follows_direction_and_returns_to_idle_after_release():
    device = "cuda"
    command = wp.array(
        np.array([[0.8, 0.0, 0.0], [-0.4, 0.0, 0.0]], dtype=np.float32), device=device
    )
    state = wp.zeros((2, 5), device=device)
    idle = wp.zeros(28, device=device)
    walk = wp.ones((32, 28), device=device)
    feet = wp.zeros((32, 2), device=device)
    heights = wp.full(32, 0.85, device=device)
    target = wp.zeros((2, 28), device=device)
    target_feet = wp.zeros((2, 2), device=device)
    target_height = wp.zeros(2, device=device)

    def advance():
        wp.launch(
            k.reference_kernel,
            2,
            inputs=[
                command,
                state,
                idle,
                walk,
                walk,
                feet,
                feet,
                heights,
                heights,
                1.25,
                0.9,
                1.0 / 30.0,
                1,
                target,
                target_feet,
                target_height,
            ],
            device=device,
        )

    for _ in range(15):
        advance()
    before = state.numpy()
    assert before[0, 2] > 0 and before[1, 2] < 0
    assert np.all(target.numpy() > 0.0)
    command.zero_()
    # Stopping is deliberately gradual now (the reference blends back to the
    # idle pose over 1.2 s), so it takes more than 15 steps to settle.
    for _ in range(45):
        advance()
    np.testing.assert_allclose(target.numpy(), 0.0, atol=1e-6)
    frozen = state.numpy()[:, 0].copy()
    advance()
    np.testing.assert_allclose(state.numpy()[:, 0], frozen, atol=1e-6)


@pytest.mark.cuda
def test_same_pose_gets_less_reward_when_support_feet_slide():
    device = "cuda"
    q = np.zeros((2, 43), dtype=np.float32)
    q[:, 2], q[:, 3] = 0.9, 1.0
    q = wp.array(q, device=device)
    v = wp.zeros((2, 34), device=device)
    angles = wp.zeros((2, 28), device=device)
    feet = wp.zeros((2, 2), device=device)
    height = wp.full(2, 0.9, device=device)
    positions = np.zeros((2, 2, 3), dtype=np.float32)
    positions[:, :, 2] = 0.0275
    previous = positions.copy()
    previous[1, :, 0] -= 0.05
    matrices = np.tile(np.eye(3, dtype=np.float32), (2, 2, 1, 1))
    command = wp.zeros((2, 3), device=device)
    rewards = wp.zeros(2, device=device)
    wp.launch(
        k.reward_kernel,
        2,
        inputs=[
            q,
            v,
            angles,
            angles,
            feet,
            height,
            wp.array(positions, dtype=wp.vec3, device=device),
            wp.array(matrices, dtype=wp.mat33, device=device),
            wp.array(np.array([0, 1], dtype=np.int32), device=device),
            wp.array(previous, dtype=wp.vec3, device=device),
            angles,
            angles,
            command,
            1.0 / 30.0,
            0,
            rewards,
        ],
        device=device,
    )
    result = rewards.numpy()
    assert result[0] > result[1] + 1.0
