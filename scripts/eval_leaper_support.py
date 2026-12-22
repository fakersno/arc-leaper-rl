"""Screen four-foot support and tracking at controlled starting phases."""

import argparse
import json
from pathlib import Path

import torch

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from scripts.build_leaper_amp import record

COMMANDS = [(0.0, 0.0), (2.2, 0.0), (5.4, 0.0), (2.2, 0.6), (-1.8, 0.0), (4.35, -0.65)]


def evaluate(ck, *, menu9=False, head=None, phases=16):
    cmd = torch.tensor(COMMANDS).repeat_interleave(phases, dim=0)
    phase = torch.arange(phases).repeat(len(COMMANDS)) / phases
    clips, stats, failed = record(ck, cmd, phase, 90, menu9=menu9, head=head)
    report = {}
    for i, command in enumerate(COMMANDS):
        s = slice(phases * i, phases * (i + 1))
        duty = 1 - clips[s, :, 32:36].mean(1)
        slip, vx, yaw, rock, vz, h = stats[s].unbind(2)
        row = dict(
            duty=duty.mean(0).tolist(),
            miss=(duty == 0).any(1).sum().item(),
            falls=int(failed[s].sum()),
            slip=slip.mean().item(),
            rock=rock.mean().item(),
            height_std_cm=100 * h.std(1).mean().item(),
            joint_accel=300 * clips[s, :, 12:24].diff(dim=1).abs().mean().item(),
            vx=vx.mean().item() + command[0],
            yaw=yaw.mean().item() + command[1],
        )
        report[str(command)] = row
        print(
            ck.stem,
            command,
            *[round(x, 2) for x in row["duty"]],
            "|",
            *[round(v, 3) for v in list(row.values())[1:]],
            flush=True,
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--play", action="store_true", help="Probe speeds used in play-amp.cmd"
    )
    p.add_argument("--charge", action="store_true")
    p.add_argument("--menu9", action="store_true")
    p.add_argument("--phases", type=int, default=16)
    args = p.parse_args()
    if args.charge:
        COMMANDS = [
            (0.0, 0.0),
            (2.2, 0.0),
            (5.4, 0.0),
            (4.35, 0.72),
            (4.35, -0.72),
            (2.2, 0.9),
            (2.2, -0.9),
            (-1.8, 0.0),
        ]
    if args.play:
        COMMANDS = [
            (0.0, 0.0),
            (1.5, 0.0),
            (3.8, 0.0),
            (-1.4, 0.0),
            (1.5, 0.6),
            (3.8, -0.65),
        ]
    configure_process()
    prepare_environment_runtime()
    args.out.mkdir(parents=True, exist_ok=True)
    for ck in args.checkpoints:
        (args.out / (ck.stem + ".json")).write_text(
            json.dumps(evaluate(ck, menu9=args.menu9, phases=args.phases), indent=2)
        )
