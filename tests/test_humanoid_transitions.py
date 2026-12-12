import numpy as np
import pytest
import warp as wp

from instantmimic.envs.humanoid_transitions import kernels as k
from instantmimic.envs.humanoid_wasd.control import command_from_keys
from scripts.analyze_locomotion_transitions import first_settled


def test_keyboard_speed_gears_preserve_turn_and_cancel_opposites():
    assert command_from_keys("WA", "slow") == (0.4, 0.6)
    assert command_from_keys("WD", "fast") == (1.15, -0.6)
    assert command_from_keys("S", "slow") == (-0.25, 0.0)
    assert command_from_keys("WS", "fast")[0] == 0.0


def test_response_requires_sustained_tolerance_and_checks_last_window():
    assert first_settled(np.array([False, True, False, True, True, True]), 3) == 3
    assert first_settled(np.array([True, False, True, False]), 2) is None
    assert first_settled(np.array([True, True, False]), 2) == 0


@pytest.mark.cuda
def test_curriculum_has_all_gears_stops_and_manual_commands_survive_capture():
    device = "cuda"
    n = 128
    commands = wp.zeros((n, 3), device=device)
    manual = wp.zeros((n, 4), device=device)
    steps = wp.array(np.full(n, 60), dtype=wp.int64, device=device)

    def launch():
        wp.launch(
            k.commands_kernel,
            n,
            inputs=[commands, manual, steps, 42, 1 / 30],
            device=device,
        )

    observed = set()
    for step in (60, 100, 150):
        steps.assign(np.full(n, step, dtype=np.int64))
        launch()
        observed.update(np.round(commands.numpy()[:, 0], 2))
    assert observed == set(np.float32([0, 0.4, 0.8, 1.15, -0.4]))
    with wp.ScopedCapture(device=device) as capture:
        launch()
    override = np.zeros((n, 4), np.float32)
    override[:, 0] = 1
    for speed, yaw in ((1.15, 0.6), (0.0, 0.0), (0.4, -0.6)):
        override[:, 1], override[:, 3] = speed, yaw
        manual.assign(override)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            commands.numpy(), np.tile([speed, 0.0, yaw], (n, 1)), atol=1e-6
        )


@pytest.mark.cuda
def test_braking_reward_penalizes_drift_without_rewriting_physics():
    q = np.zeros((2, 43), np.float32)
    q[:, 2], q[:, 3] = 0.9, 1.0
    v = np.zeros((2, 34), np.float32)
    v[1, 0] = 0.6
    q_gpu, v_gpu = wp.array(q, device="cuda"), wp.array(v, device="cuda")
    reward = wp.zeros(2, device="cuda")
    wp.launch(
        k.transition_reward_kernel,
        2,
        inputs=[
            q_gpu,
            v_gpu,
            wp.zeros((2, 3), device="cuda"),
            wp.zeros((2, 3), device="cuda"),
            1 / 30,
            0.001,
            reward,
        ],
        device="cuda",
    )
    assert reward.numpy()[0] > reward.numpy()[1] + 3.0
    np.testing.assert_array_equal(q_gpu.numpy(), q)
    np.testing.assert_array_equal(v_gpu.numpy(), v)
