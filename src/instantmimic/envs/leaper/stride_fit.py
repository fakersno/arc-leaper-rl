"""Supervised first stage for a fresh direct actor. No policy files or simulator actions."""

import logging

import torch
import warp as wp


@torch.enable_grad()
def fit_stride(env, agent, steps):
    if not env.direct_control or env.direct_anneal_start > -env.direct_anneal_steps:
        raise ValueError("Stride fitting requires direct joint targets from step zero")
    # Draw (forward, turn, phase) and compute a one-tick-ahead joint target.
    # The PPO stage learns terrain and balance feedback from simulation.
    n = 65536
    device = env.device
    speed, yaw, mode, phase = torch.rand(4, n, device=device)
    speed = torch.where(mode < 0.2, 0.0, speed * 6)
    speed = torch.where(mode > 0.87, -speed * 0.32, speed)
    yaw = torch.where(torch.rand_like(yaw) < 0.42, 0.0, 2.0 * yaw - 1)
    command = torch.stack([speed * 1.08, torch.zeros_like(speed), yaw * 1.45], 1)
    angle = phase * (2 * torch.pi)
    target = torch.empty(n, 12, device=device)
    swing = torch.empty(n, 4, device=device)
    wp.launch(
        env.gait_kernel,
        n,
        inputs=[
            wp.from_torch(command),
            wp.from_torch(phase),
            wp.from_torch(target),
            wp.from_torch(swing),
            float(env.step_dt),
            *env.gait_parameters,
        ],
    )
    labels = ((target - wp.to_torch(env.direct_neutral)) / env.direct_scale_to).clamp(
        -1.9, 1.9
    )

    # Normalized command and phase are the only inputs for this exercise. Start
    # the remaining sensor connections at zero; PPO trains all of them normally.
    x = torch.zeros(n, agent.obs_dim, device=device)
    cols = [10, 12, 49, 50]
    x[:, cols] = torch.stack(
        [(speed - 3.0) / 2.4, yaw / 0.55, angle.sin() * 1.4142, angle.cos() * 1.4142], 1
    )
    scaler = agent.obs_scaler
    scaler.running_mean[10] = 3.0
    scaler.running_variance[10] = 2.4**2
    scaler.running_variance[12] = 0.55**2
    scaler.running_variance[49:51] = 0.5
    net = agent.network
    first = next(
        layer
        for layer in net.actor_trunk.modules()
        if isinstance(layer, torch.nn.Linear)
    )
    with torch.no_grad():
        first.weight[:, [j for j in range(first.in_features) if j not in cols]] = 0
    opt = torch.optim.Adam(net.parameters(), lr=0.003, fused=True)
    for i in range(steps):
        if i == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0007
        idx = torch.randint(n - 2048, (1024,), device=device)
        pred = net.policy_mean(x[idx])
        loss = (pred - labels[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        err = (net.policy_mean(x[-2048:]) - labels[-2048:]).square().mean().sqrt()
        logging.info(
            "Fresh actor stride fit: %d steps, held-out joint RMSE %.4f rad",
            steps,
            float(err) * env.direct_scale_to,
        )
