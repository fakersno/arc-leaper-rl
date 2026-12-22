"""Tune direct residual gains with physically simulated, phase-randomized rollouts."""

import argparse
import gc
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


def train(ck, out, kind, gens, initial=None):
    rng = torch.Generator().manual_seed(5849)
    pop, rep = 48, 3
    cmd = torch.cat([CMD, torch.zeros(1, 2)])
    rows = ROWS + [8]
    mean = torch.zeros(8, 48)
    mean[-1, :12] = -0.9
    std = torch.tensor([0.15] * 12 + [0.086] * 12 + [0.068] * 24)
    frames = 75
    if initial is not None:
        # Sample more phases per candidate for infrequent falls on broken terrain.
        pop, rep, frames = 16, 6, 90
        env = OmegaConf.load(
            initial / "run_bundle/config/train_config_resolved.yaml"
        ).env
        if kind == "flat":
            pop, rep = 32, 3
        head = env.charge_head if kind == "flat" else env.terrain_heads[kind].head
        mean = torch.tensor(OmegaConf.to_container(head))[rows]
        std *= 0.8
    start = mean.clone()
    options = {
        "flat": ["flat"],
        "field": ["cross_slope", "rubble", "mixed", "pits"],
        "steps": ["ridges", "blocks", "stairs", "ramps"],
    }
    for gen in range(gens):
        if initial and gen % 3 == 0:
            gc.collect()
        k = kind if initial else options[kind][gen % len(options[kind])]
        x = mean + std * torch.randn(pop, 8, 48, generator=rng)
        x[0] = mean
        x[1] = start if initial else 0
        bank = torch.zeros(pop, 9, 48)
        bank[:, rows] = x
        phase = torch.rand(rep * 8, generator=rng).repeat(pop)
        c, s, f = record(
            ck,
            cmd.repeat(pop * rep, 1),
            phase,
            frames=frames,
            batch_heads=bank.repeat_interleave(rep * 8, 0),
            terrain=k,
            measure_load=True,
            measure_pose=True,
        )
        slip, dv, dw, rock, vz, z = s.unbind(2)
        q = c[:, :, :12].view(-1, frames, 4, 3)
        duty = 1 - c[:, :, 32:36].mean(1)
        loss = (
            1.3 * dv.mean(1).abs()
            + 1.2 * dw.mean(1).abs()
            + 1.8 * slip.mean(1)
            + 0.27 * rock.mean(1)
            + 0.13 * rock.amax(1)
            + 0.014 * c[:, :, 37].mean(1)
            + 0.4 * q.mean(1).std(1).mean(1)
            + 1.3 * (-q[:, :, :, 1] - 0.5).relu().amax(2).mean(1)
            + 3 * (0.13 - duty.amin(1)).relu()
            + 18 * f
        )
        if initial and kind == "flat":
            loss += 3.2 * dw.mean(1).abs() + 1.4 * slip.mean(1) + dv.mean(1).abs()
        loss[7::8] += 1.5 * q[7::8, :, :, 0].abs().mean((1, 2)) + 1.8 * (
            1 - duty[7::8].mean(1)
        )
        cost = loss.view(pop, rep, 8)
        score = cost.mean(1) + 0.14 * cost.std(1)
        elite = x[score.argsort(0)[: 4 if pop == 16 else 8], torch.arange(8)]
        mean = mean.lerp(elite.mean(0), 0.68)
        std = (0.4 * std + 0.6 * elite.std(0)).clamp_min(0.008)
        if (gen + 1) % 4 == 0:
            bank[0, rows] = mean
            (out / f"{kind}_{gen + 1}.json").write_text(json.dumps(bank[0].tolist()))
            print("FIT", kind, gen + 1, score[:2].mean(1).tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--refine",
        type=Path,
        help="Initialize terrain heads from a menu policy directory",
    )
    p.add_argument(
        "--steering", type=Path, help="Refine a flat policy for yaw tracking"
    )
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.steering:
        train(args.checkpoint, args.output, "flat", 28, args.steering)
    elif args.refine:
        for k in ("blocks", "ridges", "mixed", "stairs"):
            initial = args.refine / ("amp_field" if k == "mixed" else "amp_steps")
            train(args.checkpoint, args.output, k, 16, initial)
    else:
        for k, g in [("flat", 20), ("steps", 24), ("field", 20)]:
            train(args.checkpoint, args.output, k, g)
