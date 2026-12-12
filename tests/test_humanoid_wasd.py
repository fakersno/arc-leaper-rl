import numpy as np
import pytest
import warp as wp

from instantmimic.envs.humanoid_wasd import kernels as k
from instantmimic.envs.humanoid_wasd.control import command_from_keys


def test_keyboard_commands_and_opposing_keys_cancel():
    assert command_from_keys("W") == (0.8, 0.0)
    assert command_from_keys("S") == (-0.4, 0.0)
    assert command_from_keys("A") == (0.0, 0.6)
    assert command_from_keys("D") == (0.0, -0.6)
    assert command_from_keys("WA") == (0.8, 0.6)
    assert command_from_keys("WASD") == (0.0, 0.0)
    assert command_from_keys("") == (0.0, 0.0)


@pytest.mark.cuda
def test_reward_prefers_requested_motion_and_is_invariant_to_world_heading():
    # Four identical upright bodies: matching, opposite, stopped, and matching
    # after rotating the entire world motion ninety degrees.
    q = np.zeros((4, 43), dtype=np.float32)
    q[:, 2], q[:, 3] = 0.95, 1.0
    q[3, 3], q[3, 6] = np.sqrt(0.5), np.sqrt(0.5)
    v = np.zeros((4, 34), dtype=np.float32)
    v[0, 0], v[1, 0], v[3, 1] = 0.8, -0.8, 0.8
    actions = wp.zeros((4, 28), dtype=float, device="cuda")
    commands = np.zeros((4, 3), dtype=np.float32)
    commands[:, 0] = 0.8
    rewards = wp.zeros(4, dtype=float, device="cuda")
    wp.launch(
        k.reward_kernel,
        4,
        inputs=[
            wp.array(q, device="cuda"),
            wp.array(v, device="cuda"),
            actions,
            actions,
            wp.array(commands, device="cuda"),
            0,
            rewards,
        ],
        device="cuda",
    )
    result = rewards.numpy()
    assert result[0] > result[2] > result[1]
    assert result[0] == pytest.approx(result[3], abs=1e-5)


@pytest.mark.cuda
def test_falls_and_timeouts_have_distinct_flags():
    q = np.zeros((3, 43), dtype=np.float32)
    q[:, 2], q[:, 3] = 0.95, 1.0
    q[1, 2] = 0.4
    terminated = wp.zeros(3, dtype=wp.bool, device="cuda")
    truncated = wp.zeros(3, dtype=wp.bool, device="cuda")
    wp.launch(
        k.dones_kernel,
        3,
        inputs=[
            wp.array(q, device="cuda"),
            wp.array(np.array([10, 10, 450]), dtype=wp.int64, device="cuda"),
            450,
            0,
            terminated,
            truncated,
        ],
        device="cuda",
    )
    assert terminated.numpy().tolist() == [False, True, False]
    assert truncated.numpy().tolist() == [False, False, True]


@pytest.mark.cuda
def test_captured_command_graph_reads_new_key_commands():
    wp.init()
    commands = wp.zeros((1, 3), device="cuda")
    manual = wp.array(np.array([[1.0, 0.8, 0.0, 0.6]], dtype=np.float32), device="cuda")
    steps = wp.zeros(1, dtype=wp.int64, device="cuda")
    counter = wp.zeros(1, dtype=wp.int32, device="cuda")
    wp.launch(
        k.commands_kernel,
        1,
        inputs=[commands, manual, steps, counter, 42, 90],
        device="cuda",
    )
    with wp.ScopedCapture(device="cuda") as capture:
        wp.launch(
            k.commands_kernel,
            1,
            inputs=[commands, manual, steps, counter, 42, 90],
            device="cuda",
        )
    for vx, yaw in ((0.8, 0.0), (-0.4, -0.6), (0.0, 0.0)):
        manual.assign(np.array([[1.0, vx, 0.0, yaw]], dtype=np.float32))
        wp.capture_launch(capture.graph)
        wp.synchronize()
        np.testing.assert_allclose(commands.numpy()[0], [vx, 0.0, yaw])
