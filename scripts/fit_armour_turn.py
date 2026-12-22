"""Fit signed-turn output rows and support gains using lateral slopes and varied approaches."""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from scripts.fit_leaper_alignment import (
    CMD,
    ROWS,
    configure_process,
    prepare_environment_runtime,
    record,
)


def fit(ck, out):
    env = OmegaConf.load(
        ck.parents[1] / "run_bundle/config/train_config_resolved.yaml"
    ).env
    head = torch.tensor(OmegaConf.to_container(env.charge_head))
    gains = torch.tensor(OmegaConf.to_container(env.slope_feedback))
    anchors = torch.cat((head[ROWS, :24], gains[ROWS]), 1)
    mean = anchors.clone()
    sigma = torch.tensor([0.055] * 12 + [0.05] * 12 + [0.18, 0.13, 0.10])
    rng = torch.Generator().manual_seed(3217)
    pop, rep, n = 36, 4, len(CMD)
    for gen in range(24):
        x = mean + sigma * torch.randn(pop, n, 27, generator=rng)
        x[0] = mean
        x[1] = anchors
        bank = head.repeat(pop, 1, 1)
        bank[:, ROWS, :24] = x[:, :, :24]
        phases = torch.rand(rep * n, generator=rng).repeat(pop)
        spawn = torch.rand(rep, 3, generator=rng) * torch.tensor(
            [2.0, 1.8, 0.45]
        ) - torch.tensor([10.0, 0.9, 0.225])
        spawn[0] = torch.tensor([-9.0, 0.0, 0.0])
        spawn[-1, 2] += 3.14
        c, s, f = record(
            ck,
            CMD.repeat(pop * rep, 1),
            phases,
            frames=96,
            batch_heads=bank.repeat_interleave(rep * n, 0),
            terrain="cross_slope",
            measure_load=True,
            support=x[:, :, 24:].repeat_interleave(rep, 0).reshape(-1, 3),
            spawns=spawn.repeat_interleave(n, 0).repeat(pop, 1),
        )
        slip, dv, dw, rock, vz, z = s.unbind(2)
        duty = 1 - c[:, :, 32:36].mean(1)
        cost = (
            1.1 * dv.mean(1).abs()
            + 1.65 * dw.mean(1).abs()
            + 1.35 * slip.mean(1)
            + 0.55 * rock.mean(1)
            + 0.16 * c[:, :, :12:3].abs().amax(2).mean(1)
            + 3.5 * (0.08 - duty).relu().sum(1)
            + 0.32 * (duty.amin(1) == 0)
            + 25 * f
        )
        score = cost.view(pop, rep, n).mean(1)
        elite = x[score.argsort(0)[:7], torch.arange(n)]
        mean = mean.lerp(elite.mean(0), 0.72)
        sigma = (0.4 * sigma + 0.6 * elite.std(0)).clamp_min(0.004)
        if (gen + 1) % 4 == 0:
            (out / f"side_{gen + 1}.json").write_text(json.dumps(mean.tolist()))
            print(
                "FIT",
                gen + 1,
                float(score[0].mean()),
                float(score[1].mean()),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ck", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    configure_process()
    prepare_environment_runtime()
    fit(args.ck, args.out)
