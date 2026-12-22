"""Cross-entropy refinement of a direct-drive actor's output layer on flat pursuit commands."""

import argparse
import json
from pathlib import Path

import torch

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from scripts.build_leaper_amp import record


@torch.inference_mode()
def refine(ck, out, generations, population, conditional=False, resume=None, use_phase=False):
    seed = torch.Generator().manual_seed(817)
    commands = torch.tensor(
        [
            (5.4, 0.0),
            (4.35, 0.72),
            (4.35, -0.72),
            (2.2, 0.0),
            (2.2, 0.9),
            (2.2, -0.9),
            (0.0, 0.0),
            (-1.8, 0.0),
        ]
    )
    n = len(commands)
    mean = torch.zeros(n, 24) if conditional else torch.zeros(24)
    spread = torch.tensor([0.035] * 12 + [0.018] * 12)
    state = torch.load(ck, map_location="cpu", weights_only=False)
    net = state["network"]
    if not torch.allclose(net["action_mean_scale"], torch.ones(12)):
        raise ValueError("Expected unit action scale")
    weight = net["policy_head.weight"].clone()
    bias = net["policy_head.bias"].clone()
    copies = 3 if resume else 1
    if resume:
        mean = torch.tensor(json.loads(resume.read_text()))
        spread *= 0.5
        if use_phase:
            mean=torch.cat([mean,torch.zeros(n,24)],dim=1)
            spread=torch.cat([spread,torch.full((24,),.018)])
    for gen in range(generations):
        params = mean + spread * torch.randn((population, *mean.shape), generator=seed)
        params[0] = mean
        params[1] = 0
        phase = torch.rand(copies * n, generator=seed).repeat(population)
        clips, stats, failed = record(
            ck,
            commands.repeat(population * copies, 1),
            phase,
            frames=70,
            affine=params.repeat_interleave(copies, dim=0).flatten(0, 1)
            if conditional
            else params.repeat_interleave(n, dim=0),
        )
        slip, dv, dw, rock, vz, z = stats.unbind(2)
        duty = 1 - clips[:, :, 32:36].mean(1)
        skipped = (0.14 - duty.amin(1)).relu()
        accel = clips[:, :, 12:24].diff(dim=1).abs().mean((1, 2))
        cost = (
            slip.mean(1)
            + 0.26 * rock.mean(1)
            + 0.55 * dv.mean(1).abs()
            + 1.15 * dw.mean(1).abs()
            + 1.3 * z.std(1)
            + 2.5 * skipped
            + 0.45 * accel
            + 100 * failed
        )
        if conditional:
            if resume:
                cost += 1.6 * slip.mean(1) + 0.15 * rock.mean(1)
            scores = cost.reshape(population, copies, n).mean(1)
            idx = scores.argsort(dim=0)[: population // 8]
            elite = params[idx, torch.arange(n)]
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            spread = (0.35 * spread + 0.65 * elite.std(0)).clamp_min(0.003)
            if (gen + 1) % 4 == 0 or gen + 1 == generations:
                (out / f"head_{gen + 1 + (48 if use_phase else 24 if resume else 0)}.json").write_text(
                    json.dumps(mean.tolist())
                )
            print(gen, slip.mean(1)[:n].tolist(), flush=True)
            continue
        scores = cost.reshape(population, n) @ torch.tensor(
            [3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.7, 0.7]
        )
        elite = params[scores.argsort()[: population // 10]]
        mean = 0.25 * mean + 0.75 * elite.mean(0)
        spread = (0.35 * spread + 0.65 * elite.std(0)).clamp_min(0.002)
        net["policy_head.weight"] = weight * (1 + mean[:12, None])
        net["policy_head.bias"] = bias * (1 + mean[:12]) + mean[12:]
        print(
            gen,
            "base, center, elite",
            float(scores[1]),
            float(scores[0]),
            float(scores.min()),
            flush=True,
        )
        if (gen + 1) % 4 == 0 or gen + 1 == generations:
            torch.save(state, out / f"charge_{gen + 1}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--population", type=int, default=128)
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--phase", action="store_true")
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    refine(
        args.checkpoint,
        args.checkpoint.parent,
        args.generations,
        args.population,
        args.conditional,
        args.resume, args.phase,
    )
