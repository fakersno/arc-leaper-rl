"""Matched post-damage rollouts with the real nine-actuator MuJoCo models."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from instantmimic.envs.leaper.tripod_policy import WEIGHTS, crest_parameters
from scripts.train_tripod import (
    KINDS,
    LEGS,
    RUN,
    SHAPE,
    WALK,
    heading,
    simulator,
    slip_speed,
)


def contact_mean(values):
    valid = values[np.isfinite(values)]
    return valid.mean() if len(valid) else None


def rollout(job):
    kind, leg, mode, weights, states, assist, course_dir, sequence = job
    bot = simulator(
        leg, str((course_dir / ("live_" + kind)).resolve()), mode == "legacy"
    )
    if mode != "legacy":
        # The zero policy retains the same terrain planner and crest calibration.
        bot.weights = weights
        bot.obstacle = crest_parameters()
    records = []
    commands = [
        ("walk", WALK, 0.0),
        ("run", RUN, 0.0),
        ("left", WALK, 0.4),
        ("right", WALK, -0.4),
        ("pivot", 0.0, 0.45),
    ]
    if sequence:
        commands = [("sequence", WALK, 0.0)]
    for label, speed, turn in commands:
        initial = 3.5 if label == "run" else 1.5
        if kind == "mixed" and initial == 3.5:
            initial = 3.0
        with np.load(states / f"{kind}_{initial}_0.0.npz") as snap:
            q, v = snap["q"], snap["v"]
        bot.reset(q, v)
        d = bot.data
        yaw = heading(d)
        target = yaw
        rows = []
        prev = d.qpos[7:].copy()
        delta = np.zeros(9)
        for i in range(360 if sequence else 180):
            if sequence:
                speed, turn = [
                    (WALK, 0.0),
                    (RUN, 0.0),
                    (RUN, 0.4),
                    (WALK, -0.4),
                    (0.0, -0.45),
                    (0.0, 0.0),
                ][i // 60]
                if turn or not speed:
                    target = yaw
            cmd = (
                turn
                if turn
                else max(-0.32, min(0.32, 1.5 * math.remainder(target - yaw, math.tau)))
            )
            bot.step(speed, cmd, assist=assist)
            now = heading(d)
            dy = math.remainder(now - yaw, math.tau) * 30
            yaw = now
            vx, vy, vz = d.qvel[:3]
            joint = d.qpos[7:] - prev
            rows.append(
                [
                    vx * math.cos(yaw) + vy * math.sin(yaw),
                    -vx * math.sin(yaw) + vy * math.cos(yaw),
                    dy,
                    math.hypot(*d.qvel[3:5]),
                    np.abs(joint - delta).mean(),
                    slip_speed(bot),
                    d.xmat[1, 8],
                ]
            )
            delta = joint
            prev[:] = d.qpos[7:]
        r = np.array(rows)
        if sequence:
            records.append(
                dict(
                    kind=kind,
                    leg=leg,
                    policy=mode,
                    motion=label,
                    assist=assist,
                    fall=bool(r[:, 6].min() < 0.45),
                    walk=r[30:60, 0].mean(),
                    run=r[90:120, 0].mean(),
                    left=r[150:180, 2].mean(),
                    right=r[210:240, 2].mean(),
                    pivot=r[270:300, 2].mean(),
                    stop=np.linalg.norm(r[-30:, :2], axis=1).mean(),
                    slip=contact_mean(r[:, 5]),
                )
            )
            continue
        x = r[45:]
        mean = x[:, :3].mean(0)
        records.append(
            dict(
                kind=kind,
                leg=leg,
                policy=mode,
                motion=label,
                assist=assist,
                fall=bool(r[:, 6].min() < 0.45),
                speed=float(mean[0]),
                speed_error=abs(mean[0] - speed),
                yaw=float(mean[2]),
                yaw_error=abs(mean[2] - turn),
                side=np.abs(x[:, 1]).mean(),
                rock=x[:, 3].mean(),
                joint_delta2=x[:, 4].mean(),
                slip=contact_mean(x[:, 5]),
                progress=float(
                    (d.qpos[:2] - q[:2])
                    @ np.array([math.cos(target), math.sin(target)])
                ),
            )
        )
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--course-dir", type=Path, default=Path("data/leaper/terrain"))
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--no-assist", action="store_true")
    p.add_argument(
        "--policies",
        nargs="+",
        choices=["legacy", "zero", "trained"],
        default=["legacy", "zero", "trained"],
    )
    p.add_argument("--sequence", action="store_true")
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    weights = np.load(a.weights)
    jobs = [
        (
            k,
            leg,
            mode,
            weights if mode == "trained" else np.zeros(SHAPE),
            a.states,
            not a.no_assist,
            a.course_dir,
            a.sequence,
        )
        for k in KINDS
        for leg in LEGS
        for mode in a.policies
    ]
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("w") as out:
        for records in pool.map(rollout, jobs):
            for r in records:
                print(json.dumps(r, allow_nan=False), file=out)
            out.flush()


if __name__ == "__main__":
    main()
