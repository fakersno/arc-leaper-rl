"""Refine sprint, fast right and walking right rows of the flat AMP policy."""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from scripts.build_leaper_amp import record

ROWS = [0, 2, 5]
COMMANDS = torch.tensor([[5.4, 0.0], [4.35, -0.72], [2.2, -0.90]])


@torch.inference_mode()
def train(base, config, out, polish=False):
    head = torch.tensor(OmegaConf.to_container(OmegaConf.load(config).env.charge_head))
    mean = head[ROWS]
    rng = torch.Generator().manual_seed(9173 if polish else 9172)
    generations = 32 if polish else 48
    sigma = torch.tensor([0.037] * 12 + [0.019] * 36)
    pop, copies = 96, 4
    if polish:
        sigma *= 0.36
        pop, copies = 64, 6
    n = len(ROWS)
    out.mkdir(exist_ok=True, parents=True)
    for step in range(generations):
        params = mean + sigma * torch.randn(pop, n, 48, generator=rng)
        params[0] = mean
        params[1] = head[ROWS]
        phases = (
            torch.arange(copies)[:, None] + torch.rand(copies, n, generator=rng)
        ) / copies
        clips, stats, failed = record(
            base,
            COMMANDS.repeat(pop * copies, 1),
            phases.flatten().repeat(pop),
            frames=90,
            affine=params.repeat_interleave(copies, 0).flatten(0, 1),
        )
        slip, dv, dw, rock, vz, z = stats.unbind(2)
        duty = 1 - clips[:, :, 32:36].mean(1)
        accel = clips[:, :, 12:24].diff(dim=1).abs().mean((1, 2))
        cost = (
            slip.mean(1)
            + 0.18 * slip.std(1)
            + 0.10 * rock.mean(1)
            + 0.22 * accel
            + 0.85 * z.std(1)
            + 0.23 * dv.mean(1).abs()
            + 0.32 * dw.mean(1).abs()
            + 0.85 * (dv.mean(1).abs() - 0.085).relu()
            + 1.15
            * (
                dw.mean(1).abs()
                - torch.tensor([0.025, 0.135, 0.075]).repeat(pop * copies)
            ).relu()
            + 2 * (0.16 - duty.amin(1)).relu()
            + 100 * failed
        ).reshape(pop, copies, n)
        score = cost.mean(1) + 0.25 * cost.std(1)
        elite = params[score.argsort(0)[:12], torch.arange(n)]
        mean = mean.lerp(elite.mean(0), 0.78)
        floor = 0.0012 if polish else (0.004 if step < 32 else 0.0018)
        sigma = (0.4 * sigma + 0.6 * elite.std(0)).clamp_min(floor)
        if (step + 1) % 4 == 0:
            candidate = head.clone()
            candidate[ROWS] = mean
            (out / f"sprint_{step + 1}.json").write_text(json.dumps(candidate.tolist()))
        print(step, slip.mean(1).view(pop, copies, n)[0].mean(0).tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--polish", action="store_true")
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    train(args.base, args.config, args.out, args.polish)
