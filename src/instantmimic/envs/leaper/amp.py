"""Lightweight Adversarial Motion Prior (AMP) style discriminator for Leaper."""

from __future__ import annotations

import torch
import torch.nn as nn
import warp as wp


def extract_amp_features(qpos: torch.Tensor, qvel: torch.Tensor) -> torch.Tensor:
    """Extract 27-D style features: 12 joint pos, 12 scaled joint vel, 3 scaled body angular vel."""
    return torch.cat(
        [
            qpos[:, 7:19],
            0.1 * qvel[:, 6:18],
            0.2 * qvel[:, 3:6],
        ],
        dim=-1,
    )


def generate_arc_reference_transitions(
    num_samples: int = 4096,
    dt: float = 1.0 / 30.0,
    stride: float = 0.0,
    device: str = "cuda",
    seed: int = 42,
) -> torch.Tensor:
    """Sample clean 54-D (phi_t, phi_{t+1}) reference transitions from ``arc_style_gait``."""
    from .arc_mechanical import arc_style_gait

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Mix idle, walk, trot, reverse, and turning motions.
    modes = torch.randint(0, 5, (num_samples,), generator=gen)
    cmd = torch.zeros((num_samples, 3), dtype=torch.float32)
    cmd[modes == 1, 0] = 1.5
    cmd[modes == 2, 0] = 3.5
    cmd[modes == 3, 0] = -1.5
    cmd[modes == 4, 0] = torch.empty((modes == 4).sum()).uniform_(
        0.0, 2.5, generator=gen
    )
    cmd[modes == 4, 2] = torch.empty((modes == 4).sum()).uniform_(
        -0.75, 0.75, generator=gen
    )
    cmd = cmd.to(device=device)

    phase = torch.rand((num_samples,), generator=gen, device="cpu").to(device=device)
    target0 = torch.zeros((num_samples, 12), dtype=torch.float32, device=device)
    target1 = torch.zeros((num_samples, 12), dtype=torch.float32, device=device)
    swing = torch.zeros((num_samples, 4), dtype=torch.float32, device=device)

    gait_args = (dt, 0.72, 0.20, 0.12, 0.4, 1.6, stride)
    wp.launch(
        arc_style_gait,
        num_samples,
        inputs=[
            wp.from_torch(cmd),
            wp.from_torch(phase),
            wp.from_torch(target0),
            wp.from_torch(swing),
            *gait_args,
        ],
    )
    wp.launch(
        arc_style_gait,
        num_samples,
        inputs=[
            wp.from_torch(cmd),
            wp.from_torch(phase),
            wp.from_torch(target1),
            wp.from_torch(swing),
            *gait_args,
        ],
    )
    vel0 = (target1 - target0) / dt
    zero_body = torch.zeros((num_samples, 3), dtype=torch.float32, device=device)
    phi0 = torch.cat([target0, 0.1 * vel0, zero_body], dim=-1)
    phi1 = torch.cat([target1, 0.1 * vel0, zero_body], dim=-1)
    return torch.cat([phi0, phi1], dim=-1)


class AMPStyleModule(nn.Module):
    """LSGAN discriminator grading policy motion transitions against ARC reference style."""

    def __init__(
        self,
        ref_transitions: torch.Tensor,
        lr: float = 1.0e-4,
        grad_penalty: float = 5.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.grad_penalty = grad_penalty
        self.group_size = 0
        if ref_transitions.ndim == 3:
            groups, self.group_size, width = ref_transitions.shape
            if groups != 7 or self.group_size < 1 or width != 74:
                raise ValueError("Expected seven banks of paired 37-D physical frames")
            labels = torch.arange(groups, device=ref_transitions.device)[:, None, None]
            if (
                not (ref_transitions[:, :, [36, 73]] == labels).all()
                or not ref_transitions.isfinite().all()
            ):
                raise ValueError("Invalid physical reference bank")
            ref_transitions = ref_transitions.flatten(0, 1)
        feat_dim = ref_transitions.shape[1]
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        ).to(self.device)
        self.ref = ref_transitions.to(self.device)
        self.register_buffer("mean", self.ref.mean(dim=0))
        self.register_buffer("std", self.ref.std(dim=0).clamp_min(1.0e-3))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1.0e-4)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-5.0, 5.0)

    @torch.no_grad()
    def compute_reward(
        self, prev_feat: torch.Tensor, curr_feat: torch.Tensor
    ) -> torch.Tensor:
        x = self._norm(torch.cat([prev_feat, curr_feat], dim=-1))
        score = self.net(x).squeeze(-1)
        return torch.clamp(1.0 - 0.25 * (score - 1.0) ** 2, 0.0, 1.0)

    @torch.enable_grad()
    def update(
        self, policy_transitions: torch.Tensor, batch_size: int = 256
    ) -> dict[str, float]:
        n = min(batch_size, policy_transitions.shape[0], self.ref.shape[0])
        p_idx = torch.randint(0, policy_transitions.shape[0], (n,), device=self.device)
        r_idx = torch.randint(
            0, self.group_size or self.ref.shape[0], (n,), device=self.device
        )
        if self.group_size:
            # Match the command mix exactly, even for rare reverse samples.
            r_idx += policy_transitions[p_idx, -1].long() * self.group_size
        pol = self._norm(policy_transitions[p_idx].detach())
        ref = self._norm(self.ref[r_idx]).requires_grad_(True)

        d_ref = self.net(ref)
        d_pol = self.net(pol)
        loss_ref = 0.5 * ((d_ref - 1.0) ** 2).mean()
        loss_pol = 0.5 * ((d_pol + 1.0) ** 2).mean()

        grad = torch.autograd.grad(
            outputs=d_ref.sum(),
            inputs=ref,
            create_graph=True,
            retain_graph=True,
        )[0]
        gp = 0.5 * self.grad_penalty * (grad.pow(2).sum(dim=-1)).mean()

        loss = loss_ref + loss_pol + gp
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return {
            "amp_loss": float(loss.item()),
            "amp_ref_score": float(d_ref.mean().item()),
            "amp_pol_score": float(d_pol.mean().item()),
        }


def physical_features(raw) -> torch.Tensor:
    """Physical frame, shared by the demo recorder and training (37 values)."""
    feet_z = wp.to_torch(raw.mjw_data.geom_xpos)[
        :, wp.to_torch(raw._foot_ids).long(), 2
    ]
    return torch.cat(
        [
            extract_amp_features(raw.qpos, raw.qvel),
            raw.qvel[:, 2:3],
            raw.qpos[:, 2:3] - feet_z,
            (raw.feet_air_time > 0).float(),
            motion_group(raw.commands).float()[:, None],
        ],
        dim=1,
    )


def motion_group(commands: torch.Tensor) -> torch.Tensor:
    """Reverse, idle/pivot, walk, turning walk, trot, turning trot, sprint."""
    speed = commands[:, 0]
    turn = (commands[:, 2].abs() >= 0.18).long()
    return torch.where(
        speed < -0.15,
        0,
        torch.where(
            speed < 0.4,
            1,
            torch.where(speed < 2.5, 2 + turn, torch.where(speed < 4.5, 4 + turn, 6)),
        ),
    )


def reflect_bank(bank: torch.Tensor) -> torch.Tensor:
    """Sagittal reflection of both frames, preserving the unsigned turn group."""
    frames = bank.reshape(-1, 37)
    mirrored = frames.clone()
    for start in (0, 12):
        joints = frames[:, start:start+12].reshape(-1, 2, 2, 3)
        mirrored[:, start:start+12] = joints.flip(2).flatten(1)
        mirrored[:, start:start+12:3] *= -1
    mirrored[:, [24, 26]] *= -1  # axial vector: roll and yaw reverse
    mirrored[:, 28:36] = frames[:, 28:36].reshape(-1, 4, 2).flip(2).flatten(1)
    return mirrored.reshape_as(bank)
