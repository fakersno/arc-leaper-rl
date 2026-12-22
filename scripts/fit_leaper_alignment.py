"""Refine the seven moving action rows for radial alignment under load."""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from scripts.build_leaper_amp import (
    configure_process,
    prepare_environment_runtime,
    record,
)

ROWS = [0, 1, 2, 3, 4, 5, 7]
CMD = torch.tensor(
    [
        [5.4, 0.0],
        [4.35, 0.72],
        [4.35, -0.72],
        [2.2, 0.0],
        [2.2, 0.9],
        [2.2, -0.9],
        [-1.8, 0.0],
    ]
)


def fit(model, out):
    rng = torch.Generator().manual_seed(647)
    head = torch.tensor(
        OmegaConf.to_container(
            OmegaConf.load(
                model.parents[1] / "run_bundle/config/train_config_resolved.yaml"
            ).env.charge_head
        )
    )
    mean = head[ROWS]
    std = torch.tensor(
        [0.08, 0.018, 0.018] * 4 + [0.055, 0.012, 0.012] * 4 + [0.022, 0.009, 0.009] * 8
    )
    pop, n, copies = 48, len(ROWS), 3
    for gen in range(28):
        x = mean + std * torch.randn(pop, n, 48, generator=rng)
        x[0] = mean
        x[1] = head[ROWS]
        bank = head.repeat(pop, 1, 1)
        bank[:, ROWS] = x
        phase = (
            (
                (torch.arange(copies)[:, None] + torch.rand(copies, n, generator=rng))
                / copies
            )
            .flatten()
            .repeat(pop)
        )
        c, s, f = record(
            model,
            CMD.repeat(pop * copies, 1),
            phase,
            frames=75,
            batch_heads=bank.repeat_interleave(n * copies, 0),
            terrain="flat",
        )
        axis = c[:, :, :12:3]
        slip, dv, dw, rock, vz, z = s.unbind(2)
        loss = (
            axis.abs().amax(2).mean(1) * 0.50
            + axis.mean(1).abs().mean(1) * 0.62
            + slip.mean(1) * 1.15
            + dv.mean(1).abs() * 0.47
            + dw.mean(1).abs() * 0.65
            + rock.mean(1) * 0.13
            + z.std(1) * 0.95
            + 2 * (c[:, :, 32:36].mean(1).amax(1) - 0.84).relu()
            + f * 50
        )
        scores = loss.reshape(pop, copies, n).mean(1)
        elite = x[scores.argsort(0)[:7], torch.arange(n)]
        mean = mean.lerp(elite.mean(0), 0.75)
        std = (0.4 * std + 0.6 * elite.std(0)).clamp_min(0.002)
        if (gen + 1) % 4 == 0:
            bank[0, ROWS] = mean
            (out / f"align_{gen + 1}.json").write_text(json.dumps(bank[0].tolist()))
            print(
                "ALIGN",
                gen + 1,
                float(scores[0].mean()),
                float(scores[1].mean()),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    fit(args.model, args.out)
