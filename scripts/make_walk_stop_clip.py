"""Synthesize a walk-to-standstill reference clip.

The locomotion policy has no stop capability: its reference is a marching gait,
so asking it to hold zero speed while the avatar is still moving topples it
(measured in the interactive session). This clip plays the walking cycle at a
rate that ramps from 1 to 0 and blends the pose into a neutral standing pose,
so a tracking policy can bring the avatar to rest and hand back cleanly.

Usage: python scripts/make_walk_stop_clip.py
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

SOURCE = Path("data/local/wasd_natural_reference.npz")
OUT_DIR = Path("data/local")
FPS = 30.0
DURATION = 1.5
RAMP = 1.2
BLEND = 0.6
ROOT_SCALE = 0.5


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return out / np.linalg.norm(out)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    return (np.sin((1.0 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def main() -> None:
    payload = np.load(SOURCE)
    frames = payload["qpos"].astype(np.float64)
    cycle = frames.shape[0]
    standing = frames.mean(axis=0)
    standing[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
    standing[2] = float(frames[:, 2].mean())

    steps = int(round(DURATION * FPS))
    dt = 1.0 / FPS
    phase = np.zeros(steps)
    for k in range(1, steps):
        rate = 1.0 - smoothstep(k * dt / RAMP)
        phase[k] = phase[k - 1] + rate * dt * FPS
    print(
        "cycle %d frames | speed %.2f m/s | phase %.1f -> %.1f"
        % (cycle, float(payload["speed"]), phase[0], phase[-1])
    )
    if phase[-1] >= cycle:
        raise SystemExit("clip would wrap the walk cycle; shorten the ramp")

    clip = np.zeros((steps, frames.shape[1]))
    for k in range(steps):
        i = int(np.floor(phase[k]))
        f = phase[k] - i
        a = frames[i % cycle]
        b = frames[(i + 1) % cycle]
        pose = (1.0 - f) * a + f * b
        pose[3:7] = slerp(a[3:7], b[3:7], f)
        weight = smoothstep((steps - 1 - k) * dt / BLEND)
        out = (1.0 - weight) * pose + weight * standing
        out[3:7] = slerp(pose[3:7], standing[3:7], weight)
        # The standing pose is the cycle mean, so blending it in would also pull
        # the root back to the mean position and cancel the forward motion.
        out[0:2] = pose[0:2]
        # The reference cycle walks at 1.25 m/s while the locomotion policy
        # actually walks at about 0.7 m/s, so the root travel is scaled to the
        # speed the avatar really has when the stop begins.
        out[0] = clip[0, 0] + (pose[0] - frames[0, 0]) * ROOT_SCALE
        clip[k] = out

    speeds = np.linalg.norm(np.diff(clip[:, :3], axis=0), axis=1) * FPS
    print(
        "walk_decel: %d frames (%.2f s) | root speed %.2f -> %.2f m/s | peak %.2f | "
        "root x %.2f -> %.2f"
        % (steps, steps * dt, speeds[0], speeds[-1], speeds.max(), clip[0, 0], clip[-1, 0])
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "walk_decel.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("qpos", data=clip.astype(np.float32))
        handle.attrs["fps"] = FPS
    (OUT_DIR / "walk_decel.json").write_text(
        json.dumps(
            {
                "source": str(SOURCE),
                "loop_frames": cycle,
                "start_phase": float(phase[0]),
                "end_phase": float(phase[-1]),
                "phase": [float(p) for p in phase],
                "fps": FPS,
            },
            indent=2,
        )
    )
    print("   wrote", path)


if __name__ == "__main__":
    main()
