"""Fit the idle row of an AMP actor using settled, loaded joint angles."""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from scripts.build_leaper_amp import record


@torch.inference_mode()
def fit(checkpoint, out):
    config = checkpoint.parents[1] / "run_bundle/config/train_config_resolved.yaml"
    head = torch.tensor(OmegaConf.to_container(OmegaConf.load(config).env.charge_head))[:8]
    rng = torch.Generator().manual_seed(149)
    pop, copies = 96, 4
    mean = torch.zeros_like(head[6])
    mean[:12] = -0.9  # start near the symmetric neutral pose with actor feedback
    mean[13:24:3] = 0.18
    sigma = torch.tensor([0.045] * 12 + [0.035] * 12 + [0.006] * 24)
    out.mkdir(exist_ok=True, parents=True)
    for gen in range(31):
        samples = mean + sigma * torch.randn(pop, 48, generator=rng)
        samples[:, :12].clamp_min_(-0.95)
        samples[0] = mean
        samples[1] = head[6]
        heads = head.repeat(pop, 1, 1)
        heads[:, 6] = samples
        phase = (torch.arange(copies) + torch.rand(copies, generator=rng)) / copies
        clips, stats, failed = record(
            checkpoint,
            torch.zeros(pop * copies, 2),
            phase.repeat(pop),
            frames=50,
            batch_heads=heads.repeat_interleave(copies, 0),
        )
        q = clips[:, -30:, :12].reshape(-1, 30, 4, 3)
        yaw = q[:, :, :, 0].abs()
        spread = q[:, :, :, 1:].std(2)
        cost = (
            yaw.mean((1, 2))
            + 0.55 * yaw.amax((1, 2))
            + spread.mean((1, 2))
            + 2.0 * stats[:, :, 0].mean(1)
            + 0.2 * stats[:, :, 3].mean(1)
            + clips[:, :, 32:36].mean((1, 2)) * 2
            + 0.35 * (clips[:, :, 28:32].mean((1, 2)) - 1.00).abs()
            + 50 * failed
        )
        score = cost.view(pop, copies).mean(1)
        if gen % 5 == 0:
            print(
                gen,
                score[0].item(),
                "yaw_deg",
                q[:copies, :, :, 0].mean((0, 1)).rad2deg().tolist(),
                flush=True,
            )
            (out / f"idle_{gen}.json").write_text(json.dumps(heads[0].tolist()))
        elite = samples[score.argsort()[:12]]
        mean = mean.lerp(elite.mean(0), 0.8)
        sigma = (0.3 * sigma + 0.7 * elite.std(0)).clamp_min(0.001)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    fit(args.checkpoint, args.out)
