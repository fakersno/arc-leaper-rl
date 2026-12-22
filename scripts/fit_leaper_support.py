"""Fit stance feedback on side slopes, ramps and rough ground with varied headings."""

import argparse
import json
from pathlib import Path

import torch

from scripts.build_leaper_amp import (
    configure_process,
    prepare_environment_runtime,
    record,
)


def fit(model, out):
    rng = torch.Generator().manual_seed(9517)
    pop = 128
    copies = 8
    mean = torch.zeros(6)
    std = torch.tensor([0.4, 0.4, 0.4, 0.4, 0.24, 0.24])
    for gen in range(12):
        params = mean + std * torch.randn(pop, 6, generator=rng)
        params[0] = mean
        params[1] = 0.0
        cost = 0.0
        for kind in ["cross_slope", ["ramps", "pits", "rubble"][gen % 3]]:
            starts = torch.rand(copies, 3, generator=rng) * torch.tensor(
                [10.0, 4.0, 6.28]
            ) - torch.tensor([10.0, 2.0, 3.14])
            starts[0] = torch.tensor([-9.0, 0.0, 0.0])
            c, s, f = record(
                model,
                torch.zeros(pop * copies, 2),
                torch.rand(copies, generator=rng).repeat(pop),
                frames=45,
                feedback=params.repeat_interleave(copies, 0),
                terrain=kind,
                spawns=starts.repeat(pop, 1),
            )
            air = c[:, :, 32:36].mean(1)
            loss = (
                2 * air.mean(1)
                + air.amax(1)
                + 1.2 * s[:, :, 0].mean(1)
                + s[:, :, 3].mean(1)
                + 2 * s[:, :, 1].abs().mean(1)
                + 0.4 * c[:, :, ::3][:, :, :4].abs().mean((1, 2))
                + 50 * f
            )
            cost = cost + loss.view(pop, copies).mean(1) * (
                2 if kind == "cross_slope" else 1
            )
        elite = params[cost.argsort()[:12]]
        print("FIT", gen, float(cost[0]), float(cost[1]), float(cost.min()), flush=True)
        mean = mean.lerp(elite.mean(0), 0.8)
        std = (0.25 * std + 0.75 * elite.std(0)).clamp_min(0.012)
        out.write_text(json.dumps(mean.tolist()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    fit(args.model, args.out)
