"""Compare outdoor policies at the live spawn, using equal commands and starting phases."""

import argparse
import json
from pathlib import Path

import torch

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS
from scripts.build_leaper_amp import record
from scripts.launch import JOINT_NATIVE_DR

ROUGH = Path("data/leaper/policies/rough/checkpoints/agent_iter_480.pt")
COMMANDS = [
    (0.0, 0.0),
    (2.2, 0.0),
    (5.4, 0.0),
    (4.35, 0.72),
    (4.35, -0.72),
    (2.2, 0.90),
    (2.2, -0.90),
    (-1.8, 0.0),
]


def evaluate(checkpoint, terrain, phases, menu9=False):
    if menu9:
        checkpoint = JOINT_NATIVE_DR if terrain in ("flat", "mixed") else ROUGH
    commands = torch.tensor(COMMANDS).repeat_interleave(phases, dim=0)
    phase = (torch.arange(phases) / phases).repeat(len(COMMANDS))
    clips, stats, failed = record(
        checkpoint, commands, phase, frames=90, menu9=menu9, terrain=terrain,
        measure_load=terrain in ("ramps","cross_slope"),
    )
    rows = []
    for i, (v, w) in enumerate(COMMANDS):
        s = slice(i * phases, (i + 1) * phases)
        slip, dv, dw, rock, vz, z = stats[s].unbind(2)
        q = clips[s, -30:, :12].view(phases, 30, 4, 3)
        angles = clips[s, :, :12:3]
        air = clips[s, :, 32:36]
        rows.append(
            dict(
                v=v,
                w=w,
                fall=int(failed[s].sum()),
                slip=float(slip.mean()),
                vx=float(dv.mean() + v),
                yaw=float(dw.mean() + w),
                rock=float(rock.mean()),
                dv=float(dv.mean(1).abs().mean()),
                dw=float(dw.mean(1).abs().mean()),
                missing=int((clips[s, :, 32:36].mean(1) == 1).any(1).sum()),
                bias=float(angles.mean(1).abs().mean().rad2deg()),
                peak=float(angles.abs().amax(2).mean().rad2deg()),
                airborne=float(air.mean()),
                all_down=float((air.sum(2) == 0).float().mean()),
                axis=float(q[:, :, :, 0].abs().amax(2).mean().rad2deg()),
                tilt=float(q[:, :, :, 1:].std(2).mean().rad2deg()),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--menu9", action="store_true")
    p.add_argument("--phases", type=int, default=16)
    p.add_argument("--maps", nargs="+", choices=KINDS, default=KINDS)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    result = {}
    for terrain in args.maps:
        rows = evaluate(args.checkpoint, terrain, args.phases, args.menu9)
        result[terrain] = rows
        print(
            "MAP",
            terrain,
            sum(r["fall"] for r in rows),
            *[
                round(sum(r[k] for r in rows) / len(rows), 3)
                for k in ("slip", "dv", "dw", "rock")
            ],
            round(rows[0]["axis"], 2),
            flush=True,
        )
        args.out.write_text(json.dumps(result, indent=2))
