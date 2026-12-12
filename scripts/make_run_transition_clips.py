"""Synthesize accelerate / decelerate reference clips from the loaded run loop.

The run clip is a 24-frame sprint loop that starts at 2.8 m/s, so it cannot be
entered from a walking avatar and cannot hand back to one. Playing the same
loop at a variable rate produces references that start at walking speed and
ramp up, or start at sprint speed and ramp down, while keeping the sprint pose
sequence intact.

The clips are written as model-space HDF5 (`qpos` + `fps`), which the motion
loader reads without retargeting. Pair them with `motion.loop.kind: clamp`.

Usage: python scripts/make_run_transition_clips.py
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from instantmimic.bootstrap import configure_process, prepare_environment_runtime

configure_process()
prepare_environment_runtime()

from instantmimic.envs.humanoid_skills.control import SkillExpert  # noqa: E402

OUT_DIR = Path("data/local")
FPS = 30.0
SOURCE = "data/humanoid/motions/mimickit/humanoid_run.pkl"


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_rotate(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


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
    manifest = json.loads(Path("workspaces/humanoid-skills/manifest.json").read_text())
    expert = SkillExpert(manifest["skills"]["run"])
    frames = expert.raw.motion_qpos.detach().cpu().numpy().astype(np.float64)
    loop = frames.shape[0]
    loop_t = np.asarray(expert.raw.loop_root_pos_tuple, dtype=np.float64)
    loop_q = np.asarray(expert.raw.loop_root_quat_tuple, dtype=np.float64)
    loop_q = loop_q / np.linalg.norm(loop_q)
    print("loaded reference", frames.shape, "loop translation", np.round(loop_t, 3))
    print("loop rotation", np.round(loop_q, 4))
    # Ball joints store a quaternion in qpos, so interpolating them linearly
    # walks through zero whenever two frames use opposite signs and produces a
    # 30 rad/s spike in the derived reference velocity.
    model = expert.raw.model
    ball_slices = []
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_BALL:
            adr = int(model.jnt_qposadr[joint])
            ball_slices.append(slice(adr, adr + 4))
    print("ball joint qpos slices", [(s.start, s.stop) for s in ball_slices])
    # The joint arrays handed to blend_pose start at qpos[7].
    ball_joint_slices = [slice(s.start - 7, s.stop - 7) for s in ball_slices]

    def blend_pose(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        out = (1.0 - t) * a + t * b
        for sl in ball_joint_slices:
            out[sl] = slerp(a[sl], b[sl], t)
        return out

    def transform(pos: np.ndarray, quat: np.ndarray, cycles: int):
        # The environment applies the loop transform once per completed cycle
        # (see motion/warp_utils.apply_loop_transform_vec).
        for _ in range(cycles):
            pos = quat_rotate(pos, loop_q) + loop_t
            quat = quat_mul(loop_q, quat)
        return pos, quat

    def sample(phi: float) -> np.ndarray:
        i = int(np.floor(phi))
        f = phi - i
        a = frames[i % loop]
        b = frames[(i + 1) % loop]
        pa, qa = transform(a[:3].copy(), a[3:7].copy(), i // loop)
        pb, qb = transform(b[:3].copy(), b[3:7].copy(), (i + 1) // loop)
        out = np.empty(frames.shape[1])
        out[:3] = (1.0 - f) * pa + f * pb
        out[3:7] = slerp(qa, qb, f)
        out[7:] = blend_pose(a[7:], b[7:], f)
        return out

    def build(name: str, rate_fn, duration: float, walk_blend=None) -> None:
        steps = int(round(duration * FPS))
        dt = 1.0 / FPS
        phase = np.zeros(steps)
        for k in range(1, steps):
            phase[k] = phase[k - 1] + rate_fn(k * dt) * dt * FPS
        clip = np.stack([sample(p) for p in phase]).astype(np.float32)
        if walk_blend is not None:
            # Blend the pose toward the walking reference at the end that meets
            # locomotion, so both handovers happen inside the walking
            # distribution instead of at a sprint pose.
            blend_frames, at_start = walk_blend
            walk = np.load("data/local/wasd_natural_reference.npz")["qpos"].astype(
                np.float64
            )
            walk_joints = walk[:, 7:].mean(axis=0)
            for sl in ball_slices:
                # Average the ball-joint quaternions on the same hemisphere.
                ref = walk[0, sl]
                aligned = np.stack(
                    [row[sl] if np.dot(row[sl], ref) >= 0 else -row[sl] for row in walk]
                )
                mean = aligned.mean(axis=0)
                walk_joints[sl.start - 7 : sl.stop - 7] = mean / np.linalg.norm(mean)
            walk_quat = walk[0, 3:7]
            for k in range(steps):
                if at_start:
                    w = smoothstep(k / blend_frames)
                else:
                    w = smoothstep((steps - 1 - k) / blend_frames)
                # Apply even at w == 0: skipping the first frame would leave it
                # as the sprint pose and put a 1 rad jump into frame 0 -> 1.
                clip[k, 7:] = blend_pose(walk_joints, clip[k, 7:].astype(np.float64), w)
                clip[k, 3:7] = slerp(walk_quat, clip[k, 3:7].astype(np.float64), w)
        speeds = np.linalg.norm(np.diff(clip[:, :3], axis=0), axis=1) * FPS
        print(
            "%s: %d frames (%.2f s) | root speed %.2f -> %.2f m/s | peak %.2f | "
            "phase %.1f -> %.1f (loop %d) | rate %.2f -> %.2f"
            % (
                name,
                steps,
                steps * dt,
                speeds[0],
                speeds[-1],
                speeds.max(),
                phase[0],
                phase[-1],
                loop,
                rate_fn(0.0),
                rate_fn(duration),
            )
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"{name}.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("qpos", data=clip)
            handle.attrs["fps"] = FPS
        (OUT_DIR / f"{name}.json").write_text(
            json.dumps(
                {
                    "source": SOURCE,
                    "loop_frames": loop,
                    "start_phase": float(phase[0]),
                    "end_phase": float(phase[-1]),
                    "phase": [float(p) for p in phase],
                    "start_rate": float(rate_fn(0.0)),
                    "end_rate": float(rate_fn(duration)),
                    "fps": FPS,
                },
                indent=2,
            )
        )
        print("   wrote", path)

    def smoothstep(x: float) -> float:
        x = min(1.0, max(0.0, x))
        return x * x * (3.0 - 2.0 * x)

    # Walking is 0.7 m/s and the loop boundary is 2.8 m/s, so a quarter-rate
    # start matches the walk. The deceleration runs all the way down to a near
    # standstill and blends into the walking pose over its last second, so the
    # handback state is the standing pose the locomotion policy starts from.
    build(
        "run_accel",
        lambda t: 0.25 + 0.75 * smoothstep(t / 1.2),
        1.5,
        walk_blend=(18, True),
    )
    build(
        "run_decel",
        lambda t: 1.0 - 0.97 * smoothstep(t / 2.0),
        2.8,
        walk_blend=(30, False),
    )
    expert.close()


if __name__ == "__main__":
    main()
