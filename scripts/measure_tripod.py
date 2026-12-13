"""Replay the same four-legged flat-ground snapshots after removing each leg."""

import argparse
import math
from pathlib import Path

import numpy as np

from instantmimic.envs.leaper.tripod import LEGS, Tripod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("states", type=Path)
    parser.add_argument("--no-assist", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.states.glob("flat_*.npz"))
    if not paths:
        parser.error(
            "Capture flat states with measure_leaper_motion --snapshot-dir first"
        )
    print("state,leg,up_min,height_min,progress,lateral,stop_speed,angle,reverse")
    for path in paths:
        with np.load(path) as state:
            q, v = state["q"], state["v"]
        for leg in LEGS:
            robot = Tripod("data/leaper/terrain/live_flat.xml", leg, q, v)
            d = robot.data
            up, z = 1.0, 100.0

            def heading():
                return math.atan2(d.xmat[1, 3], d.xmat[1, 0])

            yaw = heading()
            axis = np.array([math.cos(yaw), math.sin(yaw)])
            for frame in range(240):
                speed, turn = (
                    (1.2, 0)
                    if frame < 90
                    else (0, 0)
                    if frame < 120
                    else (0, 0.45)
                    if frame < 180
                    else (-1, 0)
                )
                robot.step(speed, turn, assist=not args.no_assist)
                up = min(up, d.xmat[1, 8])
                z = min(z, d.qpos[2])
                if frame == 89:
                    delta = d.qpos[:2] - q[:2]
                    progress = delta @ axis
                    lateral = abs(delta @ np.array([-axis[1], axis[0]]))
                if frame == 119:
                    stop = np.linalg.norm(d.qvel[:2])
                    start = heading()
                if frame == 179:
                    angle = math.remainder(heading() - start, math.tau)
                    pos = d.qpos[:2].copy()
                    back = d.xmat[1, [0, 3]].copy()
            print(
                path.stem,
                leg,
                *np.round(
                    [up, z, progress, lateral, stop, angle, (pos - d.qpos[:2]) @ back],
                    4,
                ),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    main()
