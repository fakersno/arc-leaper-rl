"""Augmented random search (ARS) on three-legged MuJoCo rollouts."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from instantmimic.envs.leaper.tripod import LEGS, Tripod
from instantmimic.envs.leaper.tripod_policy import RUN, SHAPE, WALK, LearnedTripod

TERRAIN = Path("data/leaper/terrain")
KINDS = (
    "flat",
    "ramps",
    "stairs",
    "cross_slope",
    "rubble",
    "blocks",
    "ridges",
    "pits",
    "mixed",
)


@lru_cache(maxsize=5)
def simulator(leg, course, legacy=False):
    cls = Tripod if legacy else LearnedTripod
    extra = {} if legacy else dict(weights=np.zeros(SHAPE))
    bot = cls(
        TERRAIN / (course + ".xml"),
        leg,
        np.r_[0.0, 0.0, 5.17, 1.0, np.zeros(15)],
        np.zeros(18),
        **extra,
    )
    bot.feet = [bot.model.geom(k + "_foot").id for k in LEGS if k != leg]
    return bot


def slip_speed(bot):
    d = bot.data
    values = []
    for contact in d.contact:
        for g in contact.geom:
            if g in bot.feet:
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(
                    bot.model, d, mujoco.mjtObj.mjOBJ_GEOM, int(g), vel, 0
                )
                vel[3:] += np.cross(vel[:3], contact.pos - d.geom_xpos[g])
                values.append(math.hypot(vel[3], vel[4]))
    return np.mean(values) if values else np.nan


def heading(d):
    return math.atan2(d.xmat[1, 3], d.xmat[1, 0])


def rollout(weights, case):
    leg, kind, level, x, y, speed, turn, phase = case
    bot = simulator(leg, "extreme_atlas")
    bot.weights = weights
    x += 64 * (kind - 4)
    y += 64 * (level - 1)
    z = max(bot.ground(x + a, y + b) for a in (-1.45, 1.45) for b in (-1.45, 1.45))
    bot.reset(np.r_[x, y, z + 1.17, 1.0, np.zeros(15)], np.zeros(18))
    bot.phase = phase
    d = bot.data
    total = 0.0
    distance = 0.0
    old = d.qpos[7:].copy()
    prev = np.zeros(9)
    for i in range(105):
        rotate = turn if i < 75 else -turn
        bot.step(speed, rotate)
        if d.xmat[1, 8] < 0.6 or not np.isfinite(d.qpos[2]):
            return (total - 150) / 105
        yaw = heading(d)
        c, s = math.cos(yaw), math.sin(yaw)
        u, v, vz = d.qvel[:3]
        forward = u * c + v * s
        side = v * c - u * s
        delta = d.qpos[7:] - old
        jerk = np.abs(delta - prev).mean()
        old[:] = d.qpos[7:]
        prev = delta
        if i < 15:
            continue
        if i % 3 == 0:
            slip = slip_speed(bot)
            if np.isfinite(slip):
                total -= 0.78 * min(slip, 3.0)
        distance += forward / 30
        mismatch = abs(forward - speed)
        yaw_error = abs(d.qvel[5] - rotate)
        total += (
            3.0
            - 1.9 * min(mismatch, 3)
            - 1.2 * abs(side)
            - 1.35 * yaw_error
            - 0.32 * abs(vz)
            - 0.42 * math.hypot(*d.qvel[3:5])
            - 7 * jerk
            - 0.03 * np.abs(bot.residual).mean()
            - 0.5 * (1 - d.xmat[1, 8])
        )
    return total / 90 - 1.2 * abs(distance / 3 - speed)


def score(job):
    weights, cases = job
    return np.mean([rollout(weights, c) for c in cases])


def sample(rng, index, level):
    return (
        LEGS[index % 4],
        int(rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 8])),
        int(rng.choice([0, 1, 2, 2, 2]))
        if level == 2
        else int(rng.integers(level + 1)),
        rng.uniform(-9, -4),
        rng.uniform(-5, 5),
        float(rng.choice([WALK, WALK, RUN, RUN, RUN, 0.0, -0.9])),
        float(rng.choice([0.0, 0.0, 0.4, -0.4])),
        rng.random(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("logs/tripod_ars"))
    p.add_argument("--seed", type=int, default=482)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    weights = np.zeros(SHAPE)
    validation = [sample(rng, i, 2) for i in range(32)]
    best = -np.inf
    with (
        ProcessPoolExecutor(args.workers) as pool,
        (args.out / "training.jsonl").open("w", encoding="utf-8") as log,
    ):
        for step in range(args.iterations + 1):
            if step % 5 == 0 or step == args.iterations:
                val = float(
                    np.mean(
                        list(
                            pool.map(score, [(weights, [case]) for case in validation])
                        )
                    )
                )
                np.save(args.out / f"iter_{step}.npy", weights)
                if val > best:
                    best = val
                    np.save(args.out / "best.npy", weights)
                event = json.dumps(dict(iteration=step, validation=val, best=best))
                print(event, flush=True)
                print(event, file=log, flush=True)
            if step == args.iterations:
                break
            noise = rng.normal(size=(16, *SHAPE))
            jobs = []
            scale = 1 - 0.6 * step / args.iterations
            for j, direction in enumerate(noise):
                cases = [
                    sample(rng, step + j + offset, min(2, step // 10))
                    for offset in (0, 2)
                ]
                jobs.extend(
                    (weights + sign * 0.075 * scale * direction, cases)
                    for sign in (1, -1)
                )
            returns = np.array(list(pool.map(score, jobs))).reshape(-1, 2)
            top = np.argsort(returns.max(1))[-10:]
            diff = returns[top, 0] - returns[top, 1]
            update = np.einsum("i,ijk->jk", diff, noise[top]) / len(top)
            weights += 0.055 * scale * update / max(0.05, diff.std())
            weights = np.clip(weights, -1, 1)


if __name__ == "__main__":
    main()
