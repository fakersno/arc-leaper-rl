"""Independent flat-ground metrics, sampled across phases without training noise."""

import argparse
import json
from pathlib import Path

import torch

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from scripts.build_leaper_amp import record

# Alternate turn directions at each phase. Commands differ from demonstration clips.
CASES = {
    "reverse": (-1.2, 0.0),
    "idle": (0.0, 0.0),
    "walk": (1.6, 0.0),
    "walk_turn": (1.6, 0.42),
    "trot": (3.6, 0.0),
    "trot_turn": (3.6, 0.36),
    "sprint": (5.0, 0.0),
}


LIVE_CASES = {
    "reverse": (-1.0, 0.0),
    "idle": (0.0, 0.0),
    "walk": (2.2, 0.0),
    "walk_turn": (2.2, 0.65),
    "sprint": (5.4, 0.0),
    "sprint_turn": (5.4, 0.55),
}


def evaluate(checkpoint, cases=CASES):
    commands = torch.tensor(list(cases.values())).repeat_interleave(32, dim=0)
    commands[::2, 1] *= -1
    phases = (torch.arange(16) / 16).repeat_interleave(2).repeat(len(cases))
    clips, stats, failed = record(checkpoint, commands, phases, frames=90)
    slip, vx, yaw, wobble, vz, height = stats.unbind(2)
    air = clips[:, :, 32:36]
    # One fair vote per command/phase, including failure count.
    metrics = {
        "slip_m_s": slip.mean(1),
        "tilt_rate_rad_s": wobble.mean(1),
        "vertical_accel_m_s2": vz.diff(dim=1).abs().mean(1) * 30,
        "height_std_cm": height.std(1) * 100,
        "joint_accel_rad_s2": clips[:, :, 12:24].diff(dim=1).abs().mean((1, 2)) * 300,
        "air_fraction": air.mean((1, 2)),
        "speed_mae_m_s": vx.mean(1).abs(),
        "yaw_mae_rad_s": yaw.mean(1).abs(),
    }
    result = {}
    for i, name in enumerate(cases):
        # Straight runs have duplicate lanes, only retain one per phase.
        s = slice(32 * i, 32 * i + 32, 1 if cases[name][1] else 2)
        result[name] = {
            key: round(float(val[s].mean()), 6) for key, val in metrics.items()
        }
        result[name]["failed"] = int(failed[s].sum())
    rows = [result[name] for name in cases if name != "idle"]
    result["moving"] = {
        key: round(sum(r[key] for r in rows) / len(rows), 6) for key in metrics
    }
    result["moving"]["failed"] = sum(r["failed"] for r in rows)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--live", action="store_true", help="Use the live pursuit speeds")
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    report = {}
    for ck in args.weights:
        result = evaluate(ck, LIVE_CASES if args.live else CASES)
        report[ck.as_posix()] = result
        print(ck, result["moving"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
