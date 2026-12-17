"""Executable spec for the mechanical-feel modules.

Servo: second-order critically damped tracking with rate limits, run per
physics substep at 120 Hz.
Style: gait kernel with configurable duty factor and swing arc.
Feel: joint-acceleration, action-jerk, body-bounce and touchdown terms.
"""

import numpy as np
import pytest
import warp as wp

from instantmimic.envs.leaper.mechanical import (
    servo_step,
    style_gait,
    touchdown_cost,
)


@pytest.mark.cuda
def test_servo_second_order_tracks_step_with_inertia():
    wp.init()
    with wp.ScopedDevice("cuda" if wp.is_cuda_available() else "cpu"):
        pos = wp.zeros((1, 1), dtype=float)
        vel = wp.zeros((1, 1), dtype=float)
        target = wp.array([[1.0]], dtype=float)
        out = wp.zeros((1, 1), dtype=float)
        dt = 1.0 / 120.0
        history = []
        for _ in range(60):
            wp.launch(
                servo_step,
                (1, 1),
                inputs=[target, pos, vel, out, 0.030, 1.0, 40.0, 120.0, dt],
            )
            history.append(float(out.numpy()[0, 0]))
        history = np.array(history)
        # Monotone, never overshoots a critically damped step.
        assert np.all(np.diff(history) >= -1e-7)
        assert history.max() <= 1.0 + 1e-5
        # Inertia: after one policy step (4 substeps) still far from the target.
        assert history[3] < 0.35
        # Settles within 0.3 s (36 substeps).
        assert history[35] > 0.95


@pytest.mark.cuda
def test_servo_respects_velocity_limit():
    wp.init()
    with wp.ScopedDevice("cuda" if wp.is_cuda_available() else "cpu"):
        pos = wp.zeros((1, 1), dtype=float)
        vel = wp.zeros((1, 1), dtype=float)
        target = wp.array([[5.0]], dtype=float)
        out = wp.zeros((1, 1), dtype=float)
        wp.launch(
            servo_step,
            (1, 1),
            inputs=[target, pos, vel, out, 0.01, 1.0, 3.0, 1000.0, 1.0 / 120.0],
        )
        assert abs(float(out.numpy()[0, 0]) - 3.0 / 120.0) < 1e-6


@pytest.mark.cuda
def test_style_gait_keeps_phase_and_respects_duty():
    wp.init()
    n = 4
    with wp.ScopedDevice("cuda" if wp.is_cuda_available() else "cpu"):
        smooth = wp.array(np.tile([[1.0, 0.0, 0.0]], (n, 1)), dtype=float)
        phase = wp.array([0.0, 0.1, 0.5, 0.9], dtype=float)
        target = wp.zeros((n, 12), dtype=float)
        swing = wp.zeros((n, 4), dtype=float)
        wp.launch(
            style_gait,
            n,
            inputs=[smooth, phase, target, swing, 1.0 / 30.0, 0.85, 0.32, 0.08, 0.4, 1.6],
        )
        s = swing.numpy()
        # Phase 0: all four legs in stance.
        np.testing.assert_allclose(s[0], 0.0, atol=1e-6)
        # Phase 0.9 with duty 0.75: at least one leg in swing, lift bounded.
        assert s[3].max() > 0.0
        assert s[3].max() <= 0.32 + 1e-5
        # Phase advances by dt * frequency * amp (blend 0.5 -> frequency 1.38).
        np.testing.assert_allclose(
            phase.numpy()[1], 0.1 + (1.0 / 30.0) * 1.38, atol=1e-5
        )


@pytest.mark.cuda
def test_touchdown_cost_penalises_impact_but_not_airborne_motion():
    wp.init()
    n = 3
    with wp.ScopedDevice("cuda" if wp.is_cuda_available() else "cpu"):
        feet = np.zeros((n, 4, 3), np.float32)
        feet[:, :, 2] = 0.16  # on the ground
        old = feet.copy()
        old[:, :, 2] = 0.40  # dropped 0.24 m during the step
        feet[2, :, 2] = 0.60  # airborne
        old[2, :, 2] = 0.80
        rewards = wp.array([1.0, 1.0, 1.0], dtype=float)
        wp.launch(
            touchdown_cost,
            n,
            inputs=[
                wp.array(feet, dtype=wp.vec3),
                wp.array(old, dtype=wp.vec3),
                wp.zeros((n, 18), dtype=float),
                wp.zeros((n, 18), dtype=float),
                wp.array([0, 1, 2, 3], dtype=int),
                1.0 / 30.0,
                0.05,
                0.0,
                0.0,
                rewards,
            ],
        )
        r = rewards.numpy()
        assert r[0] < 0.9
        np.testing.assert_allclose(r[2], 1.0, atol=1e-6)
