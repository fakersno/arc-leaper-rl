"""Compare leg loading, sustained tucking and terrain tracking for the interactive policies."""

import argparse
import json
from pathlib import Path

import torch

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS
from instantmimic.envs.leaper.posture import posture_speed
from scripts.build_leaper_amp import record
from scripts.eval_charge_field import COMMANDS, ROUGH
from scripts.launch import JOINT_NATIVE_DR


def evaluate(ck, kind, phases, phase_offset=0.0, live_limits=False, *, menu9=False):
    if menu9:
        ck = JOINT_NATIVE_DR if kind in ("flat", "mixed") else ROUGH
    inputs = (
        [(posture_speed(kind, v, bool(w)), w) for v, w in COMMANDS]
        if live_limits
        else COMMANDS
    )
    commands = torch.tensor(inputs).repeat_interleave(phases, dim=0)
    phase = ((torch.arange(phases) + phase_offset) / phases).repeat(len(COMMANDS))
    c, s, f = record(
        ck, commands, phase, 90, terrain=kind, measure_load=True, measure_pose=True,
        menu9=menu9,
    )
    rows = []
    for i, (v, w) in enumerate(inputs):
        ix = slice(i * phases, (i + 1) * phases)
        q = c[ix, :, :12].reshape(phases, 90, 4, 3)
        air = c[ix, :, 32:36]
        duty = 1 - air.mean(1)
        # Ignore a one-tick contact gap when counting steps.
        touchdown = (air[:, :-2] * air[:, 1:-1] * (1 - air[:, 2:])).sum(1)
        slip, dv, dw, rock, vz, z = s[ix].unbind(2)
        rows.append(
            dict(
                v=v,
                w=w,
                falls=int(f[ix].sum()),
                miss=int((duty.amin(1) == 0).sum()),
                support=float(duty.amin(1).mean()),
                leg_duty=duty.mean(0).tolist(),
                min_steps=float(touchdown.amin(1).mean()),
                all_down=float((air.sum(2) == 0).float().mean()),
                tilt=float(c[ix, :, 37].mean()),
                tuck=float((q[:, :, :, 1] < -0.65).any(2).float().mean()),
                axis=float(q[:, :, :, 0].abs().amax(2).mean().rad2deg()),
                asym=float(q[:, :, :, 1:].mean(1).std(1).mean().rad2deg()),
                slip=float(slip.mean()),
                vx=float(dv.mean() + v),
                yaw=float(dw.mean() + w),
                dv=float(dv.mean(1).abs().mean()),
                dw=float(dw.mean(1).abs().mean()),
                rock=float(rock.mean()),
            )
        )
    return rows


def menu_checkpoint(root, kind):
    name = (
        "amp_charge"
        if kind == "flat"
        else "amp_steps"
        if kind in ("ramps", "stairs", "blocks", "ridges")
        else "amp_field"
    )
    return root / name / "checkpoints/best_agent.pt"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--maps",
        nargs="+",
        choices=KINDS,
        default=[
            "flat",
            "cross_slope",
            "rubble",
            "pits",
            "blocks",
            "ridges",
            "stairs",
            "ramps",
            "mixed",
        ],
    )
    p.add_argument("--phases", type=int, default=48)
    p.add_argument("--menu9", action="store_true", help="Use play.cmd 9 routing and stride")
    p.add_argument(
        "--live-limits", action="store_true", help="Use menu 10 posture sprint limits"
    )
    p.add_argument(
        "--phase-offset",
        type=float,
        default=0.0,
        help="Offset in phase bins for held-out tests",
    )
    a = p.parse_args()
    if a.phases < 1 or not 0 <= a.phase_offset < 1:
        p.error("Use a positive phase count and a phase offset in [0, 1)")
    configure_process()
    prepare_environment_runtime()
    result = {}
    for k in a.maps:
        ck = menu_checkpoint(a.model, k) if a.model.is_dir() else a.model
        rows = evaluate(ck, k, a.phases, a.phase_offset, a.live_limits, menu9=a.menu9)
        result[k] = rows
        print(
            "MAP",
            k,
            sum(r["falls"] for r in rows),
            sum(r["miss"] for r in rows[1:]),
            *[
                round(sum(r[m] for r in rows[1:]) / 7, 3)
                for m in ("tuck", "tilt", "asym", "slip", "dv", "dw")
            ],
            flush=True,
        )
        a.out.write_text(json.dumps(result, indent=2))
