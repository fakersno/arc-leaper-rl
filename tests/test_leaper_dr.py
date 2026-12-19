"""Unit tests for Leaper domain randomization, push disturbances, and slip cost."""

import torch
import warp as wp

from instantmimic.envs.leaper.arc_mechanical import (
    apply_obs_noise_kernel,
    apply_push_disturbance_kernel,
    randomize_action_gain_kernel,
    randomize_friction_kernel,
    randomize_mass_kernel,
    scale_ctrl_gain_kernel,
)
from instantmimic.envs.leaper.natural import support_cost


def test_action_gain_randomization_and_ctrl_scaling():
    n = 16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wp.init()
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[:8] = True
    gain = torch.ones((n, 12), dtype=torch.float32, device=device)
    counter = torch.tensor([42], dtype=torch.int32, device=device)
    wp.launch(
        randomize_action_gain_kernel,
        (n, 12),
        inputs=[wp.from_torch(mask), wp.from_torch(gain), 0.15, wp.from_torch(counter), 7],
    )
    assert torch.allclose(gain[8:], torch.ones((8, 12), device=device))
    assert float(gain[:8].min()) >= 0.85 - 1e-5
    assert float(gain[:8].max()) <= 1.15 + 1e-5
    assert float(gain[:8].std()) > 0.01

    qpos = torch.zeros((n, 19), dtype=torch.float32, device=device)
    ctrl = torch.full((n, 12), 0.5, dtype=torch.float32, device=device)
    expected = ctrl * gain
    wp.launch(
        scale_ctrl_gain_kernel,
        (n, 12),
        inputs=[wp.from_torch(ctrl), wp.from_torch(qpos), wp.from_torch(gain)],
    )
    assert torch.allclose(ctrl, expected, atol=1e-6)


def test_push_disturbance_and_obs_noise():
    n = 64
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wp.init()
    qvel = torch.zeros((n, 18), dtype=torch.float32, device=device)
    steps = torch.full((n,), 120, dtype=torch.int64, device=device)
    counter = torch.tensor([10], dtype=torch.int32, device=device)
    wp.launch(
        apply_push_disturbance_kernel,
        n,
        inputs=[
            wp.from_torch(qvel),
            wp.from_torch(steps),
            wp.from_torch(counter),
            1.0,
            120,
            0.8,
            0.4,
            99,
        ],
    )
    assert float(qvel[:, 0].abs().max()) <= 0.8 + 1e-5
    assert float(qvel[:, 1].abs().max()) <= 0.8 + 1e-5
    assert float(qvel[:, 5].abs().max()) <= 0.4 + 1e-5
    assert float(qvel[:, :2].abs().mean()) > 0.1
    assert torch.allclose(qvel[:, 6:], torch.zeros((n, 12), device=device))

    obs = torch.zeros((n, 144), dtype=torch.float32, device=device)
    wp.launch(
        apply_obs_noise_kernel,
        (n, 63),
        inputs=[wp.from_torch(obs), 0.02, wp.from_torch(counter), 123],
    )
    assert float(obs[:, :63].std()) > 0.01
    assert torch.allclose(obs[:, 63:], torch.zeros((n, 81), device=device))


def test_support_cost_slip_weight_scales_penalty():
    assert support_cost is not None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wp.init()
    n = 1
    v = torch.zeros((n, 18), dtype=torch.float32, device=device)
    cvel = torch.zeros((n, 2, 6), dtype=torch.float32, device=device)
    cvel[0, 1, 3] = 1.0  # linear x vel = 1.0 m/s
    com = torch.zeros((n, 2, 3), dtype=torch.float32, device=device)
    feet = torch.zeros((n, 4, 3), dtype=torch.float32, device=device)
    ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    bodies = torch.ones(4, dtype=torch.int32, device=device)
    state = torch.zeros((n, 4), dtype=torch.float32, device=device)
    h = torch.zeros((4, 4), dtype=torch.float32, device=device)
    actions = torch.zeros((n, 12), dtype=torch.float32, device=device)
    previous = torch.zeros((n, 12), dtype=torch.float32, device=device)

    r_low = torch.tensor([5.0], dtype=torch.float32, device=device)
    r_high = torch.tensor([5.0], dtype=torch.float32, device=device)
    common = [
        wp.from_torch(v),
        wp.from_torch(cvel, dtype=wp.spatial_vector),
        wp.from_torch(com, dtype=wp.vec3),
        wp.from_torch(feet, dtype=wp.vec3),
        wp.from_torch(ids),
        wp.from_torch(bodies),
        wp.from_torch(state),
        wp.from_torch(h),
        10.0,
        10.0,
        1.0,
        wp.from_torch(actions),
        wp.from_torch(previous),
    ]
    wp.launch(support_cost, n, inputs=common + [0.24, 2.0, wp.from_torch(r_low)])
    wp.launch(support_cost, n, inputs=common + [0.55, 3.0, wp.from_torch(r_high)])
    assert float(r_high[0]) < float(r_low[0])


def test_friction_and_mass_randomization():
    n, ngeom, nbody = 16, 8, 6
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wp.init()
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[:10] = True
    counter = torch.tensor([15], dtype=torch.int32, device=device)

    base_f = torch.tensor([[1.0, 0.01, 0.001]] * ngeom, dtype=torch.float32, device=device)
    geom_f = base_f.unsqueeze(0).expand(n, -1, 3).clone()
    wp.launch(
        randomize_friction_kernel,
        (n, ngeom),
        inputs=[
            wp.from_torch(mask),
            wp.from_torch(base_f, dtype=wp.vec3),
            wp.from_torch(geom_f, dtype=wp.vec3),
            0.35,
            wp.from_torch(counter),
            77,
        ],
    )
    assert torch.allclose(geom_f[10:, :, 0], torch.ones((6, ngeom), device=device))
    assert float(geom_f[:10, :, 0].min()) >= 0.65 - 1e-5
    assert float(geom_f[:10, :, 0].max()) <= 1.35 + 1e-5
    assert float(geom_f[:10, :, 0].std()) > 0.05

    base_m = torch.full((nbody,), 10.0, dtype=torch.float32, device=device)
    body_m = base_m.unsqueeze(0).expand(n, -1).clone()
    wp.launch(
        randomize_mass_kernel,
        (n, nbody),
        inputs=[
            wp.from_torch(mask),
            wp.from_torch(base_m),
            wp.from_torch(body_m),
            0.20,
            wp.from_torch(counter),
            88,
        ],
    )
    # World body (index 0) remains untouched; unmasked envs remain untouched.
    assert torch.allclose(body_m[:, 0], torch.full((n,), 10.0, device=device))
    assert torch.allclose(body_m[10:, 1:], torch.full((6, nbody - 1), 10.0, device=device))
    assert float(body_m[:10, 1:].min()) >= 8.0 - 1e-4
    assert float(body_m[:10, 1:].max()) <= 12.0 + 1e-4
    assert float(body_m[:10, 1:].std()) > 0.2

