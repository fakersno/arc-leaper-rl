"""Select a crest-response gait on the training atlas with cross entropy search."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from instantmimic.envs.leaper.tripod_policy import WEIGHTS
from scripts.train_tripod import LEGS, RUN, WALK, rollout, simulator


def evaluate(job):
    control, case, weights = job
    bot = simulator(case[0], "extreme_atlas")
    bot.obstacle = control
    return rollout(weights, case)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--out", type=Path, default=Path("logs/tripod_ars/crests.jsonl")
    )
    args = parser.parse_args()
    weights = np.load(args.weights, allow_pickle=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(518)
    low = np.array([-0.25, -0.13, -0.10, -0.55, -0.2, -0.28, 0.0])
    high = np.array([0.30, 0.09, 0.26, 0.8, 0.24, 0.34, 0.55])
    mean = (low + high) / 2
    std = (high - low) / 3
    with ProcessPoolExecutor(10) as pool, args.out.open("w", encoding="utf-8") as log:
        best = np.zeros(7)
        for i in range(8):
            cases = [
                (
                    leg,
                    6,
                    2,
                    rng.uniform(-9, -4),
                    rng.uniform(-3, 3),
                    speed,
                    turn,
                    rng.random(),
                )
                for leg in LEGS
                for speed, turn in [
                    (WALK, 0.0),
                    (RUN, 0.0),
                    (WALK, rng.choice([-0.4, 0.4])),
                ]
            ]
            candidates = np.clip(rng.normal(mean, std, (24, 7)), low, high)
            candidates[0] = 0
            candidates[1] = best
            returns = np.array(
                list(
                    pool.map(
                        evaluate,
                        [(row, c, weights) for row in candidates for c in cases],
                        chunksize=3,
                    )
                )
            ).reshape(len(candidates), -1)
            score = returns.mean(1)
            elite = candidates[np.argsort(score)[-6:]]
            mean = elite.mean(0)
            std = np.maximum(0.05 * (high - low), elite.std(0))
            best = candidates[score.argmax()]
            record = json.dumps(
                dict(
                    round=i, baseline=score[0], reward=max(score), params=best.tolist()
                )
            )
            print(record, file=log, flush=True)
            print(record, flush=True)


if __name__ == "__main__":
    main()
