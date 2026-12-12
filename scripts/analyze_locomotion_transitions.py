"""Measure raw-command tracking and braking from a bounded physical rollout."""

import argparse
import json
from pathlib import Path

import numpy as np


def first_settled(mask, hold):
    """Start of the first sustained tolerance window; None if never reached."""
    for i in range(len(mask) - hold + 1):
        if mask[i : i + hold].all():
            return i
    return None


def analyze(directory):
    directory = Path(directory)
    raw = json.loads((directory / "evaluation.json").read_text())
    rows = np.loadtxt(directory / "evaluation.csv", delimiter=",", skiprows=1)
    dt = float(np.median(np.diff(rows[:, 0])))
    segments, starts, brakes = [], [], []
    previous = np.zeros(2)
    for i, segment in enumerate(raw["segments"]):
        block = rows[rows[:, 1] == i]
        command = block[0, [2, 3]]
        tail = block[-round(1 / dt) :]
        planar = np.linalg.norm(block[:, 4:6], axis=1)
        is_stop = bool(np.max(np.abs(command)) < 0.01)
        long = len(block) * dt >= 1.9
        steady = bool(
            abs(tail[:, 4].mean() - command[0]) <= 0.20
            and abs(tail[:, 6].mean() - command[1]) <= 0.25
            and np.abs(tail[:, 5]).mean() <= 0.20
            and (not is_stop or np.linalg.norm(tail[:, 4:6], axis=1).mean() <= 0.15)
            and not block[:, 8].any()
        )
        item = {
            "label": segment["label"],
            "seconds": len(block) * dt,
            "command": command.tolist(),
            "tail_forward": float(tail[:, 4].mean()),
            "tail_yaw": float(tail[:, 6].mean()),
            "steady_checked": long,
            "steady_passed": steady if long else None,
        }
        if command[0] > 0.1 and command[0] - previous[0] > 0.25:
            tolerance = max(0.12, 0.2 * command[0])
            index = first_settled(
                np.abs(block[:, 4] - command[0]) <= tolerance, round(0.2 / dt)
            )
            response = None if index is None else (index + 1) * dt
            starts.append(
                {
                    "label": segment["label"],
                    "response_seconds": response,
                    "long_segment": long,
                }
            )
            item["speed_response_seconds"] = response
        if is_stop and np.max(np.abs(previous)) > 0.1:
            index = first_settled(
                (planar <= 0.15) & (np.abs(block[:, 6]) <= 0.2), round(0.3 / dt)
            )
            response = None if index is None else (index + 1) * dt
            end = len(block) if index is None else index + 1
            distance = float(planar[:end].sum() * dt)
            brakes.append(
                {
                    "label": segment["label"],
                    "settle_seconds": response,
                    "distance_m": distance,
                }
            )
            item["braking_seconds"], item["braking_distance_m"] = response, distance
        segments.append(item)
        previous = command
    valid = rows[:, 8] == 0
    moving = (np.abs(rows[:, 2]) > 0.1) | (np.abs(rows[:, 3]) > 0.1)
    angular = np.diff(rows[:, 6]) / dt
    report = {
        "checkpoint": raw["checkpoint"],
        "seconds": float(len(rows) * dt),
        "falls": int(rows[:, 8].sum()),
        "forward_mae": float(np.abs(rows[valid, 4] - rows[valid, 2]).mean()),
        "yaw_mae": float(np.abs(rows[valid, 6] - rows[valid, 3]).mean()),
        "yaw_acceleration_rms": float(np.sqrt(np.mean(angular**2))),
        "start_responses": starts,
        "brakes": brakes,
        "steady_passed": all(
            s["steady_passed"] for s in segments if s["steady_checked"]
        ),
        "long_start_response_passed": all(
            s["response_seconds"] is not None and s["response_seconds"] <= 1.25
            for s in starts
            if s["long_segment"]
        ),
        "braking_passed": bool(brakes)
        and all(
            b["settle_seconds"] is not None and b["settle_seconds"] <= 1.0
            for b in brakes
        ),
        "segments": segments,
        "criteria": "fixed single-policy rollout; last 1s for holds >=1.9s: forward error <=0.20m/s, yaw error <=0.25rad/s, lateral <=0.20m/s; stops planar <=0.15m/s; rise: within max(0.12m/s,20%) for 0.2s in <=1.25s; brake: planar <=0.15m/s and abs yaw <=0.20rad/s for 0.3s in <=1.0s; time from raw command, not filtered reference",
    }
    quality_path = directory / "foot-diagnostics.csv"
    if quality_path.exists():
        quality = np.loadtxt(quality_path, delimiter=",", skiprows=1)
        heights, speeds = quality[:, [1, 3]], quality[:, [2, 4]]
        contact = (heights < 0.015) & (moving & valid)[:, None]
        report["stance_foot_planar_speed_mean"] = (
            float(speeds[contact].mean()) if contact.any() else None
        )
    report["passed"] = (
        report["falls"] == 0
        and report["steady_passed"]
        and report["long_start_response_passed"]
        and report["braking_passed"]
    )
    (directory / "transitions.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = analyze(args.directory)
    print(json.dumps({k: v for k, v in result.items() if k != "segments"}, indent=2))
