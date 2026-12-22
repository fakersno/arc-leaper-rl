import numpy as np
import pytest
import warp as wp

from instantmimic.envs.leaper.natural import motion_cost


@pytest.mark.cuda
def test_motion_cost_separates_support_swing_and_terrain():
    wp.init()
    n = 7
    vel = np.zeros((n, 18), np.float32)
    vel[1:3, 2] = 1
    state = np.zeros((n, 8), np.float32)
    state[2, 2] = 0.5
    actions = np.zeros((n, 12), np.float32)
    actions[3, 0] = 1
    feet = np.zeros((n, 4, 3), np.float32)
    feet[:, :, 2] = 0.16
    old = feet.copy()
    feet[4:, 0, 0] = 0.1
    old[5, 0, 2] = 0.4
    with wp.ScopedDevice("cuda" if wp.is_cuda_available() else "cpu"):
        rewards = wp.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -10.0], dtype=float)
        wp.launch(
            motion_cost,
            n,
            inputs=[
                wp.array(vel),
                wp.array(actions),
                wp.zeros_like(wp.array(actions)),
                wp.array(feet, dtype=wp.vec3),
                wp.array([0, 1, 2, 3], dtype=int),
                wp.array(old, dtype=wp.vec3),
                wp.array(state),
                wp.zeros((3, 3), dtype=float),
                1.0,
                1.0,
                1.0,
                0.1,
                rewards,
            ],
        )
        np.testing.assert_allclose(
            rewards.numpy(), [1, 0.84, 1, 0.984, 0.94, 1, -10], atol=1e-5
        )


def test_support_cost_distinguishes_rolling_from_sliding():
    from instantmimic.envs.leaper.natural import support_cost

    wp.init()
    n = 5
    feet = np.zeros((n, 4, 3), np.float32)
    feet[:, :, 2] = 0.4
    feet[:, 0, 2] = 0.16
    feet[2, 0, 2] = 0.3
    twist = np.zeros((n, 2, 6), np.float32)
    twist[:, 1, 3] = 0.8
    twist[1, 1, 1] = 5.0  # 5 rad/s at 16 cm cancels the forward translation.
    state = np.zeros((n, 8), np.float32)
    state[3, 2] = 0.5
    with wp.ScopedDevice("cpu"):
        rewards = wp.array([1.0, 1.0, 1.0, 1.0, -10.0], dtype=float)
        actions = wp.zeros((n, 12), dtype=float)
        wp.launch(
            support_cost,
            n,
            inputs=[
                wp.zeros((n, 18), dtype=float),
                wp.array(twist, dtype=wp.spatial_vector),
                wp.array(np.repeat(feet[:, :1], 2, axis=1), dtype=wp.vec3),
                wp.array(feet, dtype=wp.vec3),
                wp.array([0, 1, 2, 3], dtype=int),
                wp.array([1, 1, 1, 1], dtype=int),
                wp.array(state),
                wp.zeros((3, 3), dtype=float),
                1.0,
                1.0,
                1.0,
                actions,
                actions,
                0.24,
                2.0,
                rewards,
            ],
        )
        np.testing.assert_allclose(
            rewards.numpy(), [1 - 0.24 * 0.8**2, 1, 1, 1, -10], atol=1e-5
        )
