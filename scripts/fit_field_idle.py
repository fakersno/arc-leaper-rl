"""Select idle actor feedback gains against a suite of uneven surfaces."""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS
from scripts.build_leaper_amp import record


def fit(checkpoint, flat, out):
    idle = torch.tensor(OmegaConf.to_container(OmegaConf.load(flat).env.charge_head)[8])
    combos = torch.cartesian_prod(
        torch.tensor([0.0, 0.1, 0.25, 0.5, 1.0]),
        torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
    )
    weights = combos[:, [0, 1, 1]].repeat(1, 4)
    heads = torch.zeros(len(combos), 8, 48)
    heads[:, 6] = idle * weights.repeat(1, 4)
    phases = 12
    scores = []
    for kind in KINDS[1:]:
        c, s, fail = record(
            checkpoint,
            torch.zeros(len(combos) * phases, 2),
            (torch.arange(phases) / phases).repeat(len(combos)),
            frames=90,
            terrain=kind,
            batch_heads=heads.repeat_interleave(phases, 0),
        )
        q = c[:, -30:, :12].view(-1, 30, 4, 3)
        metrics = (
            torch.stack(
                [
                    fail.float(),
                    q[:, :, :, 0].abs().amax(2).mean(1),
                    c[:, -30:, 32:36].mean((1, 2)),
                    s[:, :, 0].mean(1),
                    s[:, :, 3].mean(1),
                    s[:, :, 1].abs().mean(1),
                ],
                dim=-1,
            )
            .view(len(combos), phases, -1)
            .mean(1)
        )
        scores.append(metrics)
        score = torch.stack(scores).mean(0)
        cost = score @ torch.tensor([25.0, 0.75, 2.0, 1.5, 1.0, 3.0])
        index = int(cost.argmin())
        print("FIT", kind, index, score[index].tolist(), flush=True)
        out.write_text(
            json.dumps(
                dict(
                    weights=combos.tolist(),
                    scores=score.tolist(),
                    selected=index,
                    rest=heads[index, 6].tolist(),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["checkpoint", "flat", "out"]:
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    fit(args.checkpoint, args.flat, args.out)
