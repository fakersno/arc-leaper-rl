"""Fit shared joint feedback from actual slope contact forces, speed and direction errors."""

import argparse
import json
from pathlib import Path

import torch

from scripts.fit_leaper_alignment import (
    CMD,
    configure_process,
    prepare_environment_runtime,
    record,
)


def fit(model, out):
    rng = torch.Generator().manual_seed(5173)
    pop, n, copies = 64, len(CMD), 3
    mean = torch.zeros(3)
    std = torch.tensor([0.46, 0.35, 0.35])
    for gen in range(10):
        x = mean + std * torch.randn(pop, 3, generator=rng)
        x[0] = mean
        x[1] = 0.0
        phase = torch.rand(n * copies, generator=rng).repeat(pop)
        starts = (
            torch.tensor([[-9.0, 0.0, 0.0], [-8.0, 0.3, 3.14], [-6.0, -0.7, 0.18]])
            .repeat_interleave(n, 0)
            .repeat(pop, 1)
        )
        c, s, f = record(
            model,
            CMD.repeat(pop * copies, 1),
            phase,
            frames=90,
            support=x.repeat_interleave(n * copies, 0),
            terrain="cross_slope",
            spawns=starts,
            measure_load=True,
        )
        slip, dv, dw, rock, vz, z = s.unbind(2)
        duty = 1 - c[:, :, 32:36].mean(1)
        loss = (
            1.2 * dv.mean(1).abs()
            + dw.mean(1).abs()
            + 0.7 * slip.mean(1)
            + 0.6 * rock.mean(1)
            + 0.24 * c[:, :, :12:3].abs().amax(2).mean(1)
            + 6 * (0.14 - duty).relu().sum(1)
            + 0.55 * (duty.amin(1) == 0)
            + 25 * f
        )
        scores = loss.reshape(pop, -1).mean(1)
        elite = x[scores.argsort()[:9]]
        print(
            "SUPPORT",
            gen,
            mean.tolist(),
            scores[0:2].tolist(),
            float(scores.min()),
            flush=True,
        )
        mean = mean.lerp(elite.mean(0), 0.85)
        std = (0.25 * std + 0.75 * elite.std(0)).clamp_min(0.009)
        out.write_text(json.dumps(mean.tolist()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    fit(a.model, a.out)
