"""Distilled joint targets for a four-leg direct policy."""

import torch
from torch import nn


def posture_speed(kind, forward, turning):
    """Limit sprint commands where the four-leg policy loses footholds."""
    if kind == "ridges":
        return min(forward, 3.2)
    if kind == "blocks" and turning:
        return min(forward, 3.45)
    return forward


def posture_inputs(phase, stride, scan):
    t = phase.reshape(-1, 1) * (2 * torch.pi)
    return torch.cat(
        (
            stride[:, :1] / 6,
            stride[:, 1:2],
            stride[:, 2:3] / 2,
            torch.sin(t),
            torch.cos(t),
            torch.sin(2 * t),
            torch.cos(2 * t),
            torch.sin(3 * t),
            torch.cos(3 * t),
            scan.clamp(-1.5, 1.5),
        ),
        1,
    )


def posture_net():
    return nn.Sequential(
        nn.Linear(90, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, 128),
        nn.SiLU(),
        nn.Linear(128, 12),
    )
