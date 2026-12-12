"""Control five learned motions on one persistent, physical humanoid."""

import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.humanoid_skills.control import HumanoidSkillsController, yaw_of
from instantmimic.envs.humanoid_wasd.control import command_from_keys


def scenario(controller, probe=None):
    if probe:
        names = [probe]
        steps = [("STAND", 0.0, 0.0, False, None, 2.0)]
    else:
        names = ["spinkick", "backflip", "cartwheel"]
        steps = [
            ("STAND", 0.0, 0.0, False, None, 2.0),
            ("WALK", 0.8, 0.0, False, None, 3.0),
            ("STOP", 0.0, 0.0, False, None, 2.0),
        ]
    for name in names:
        duration = (controller.experts[name].frames + 45) / 30 + 2.0
        steps.extend(
            [
                (name.upper(), 0.8 if name == "run" else 0.0, 0.0, name == "run", name, duration),
                ("WALK AFTER " + name, 0.8, 0.0, False, None, 2.0),
                ("STOP", 0.0, 0.0, False, None, 2.0),
            ]
        )
    if not probe:
        # Run exits at sprint speed, so it runs last and cannot mask the others.
        steps.extend(
            [
                ("RUN", 0.8, 0.0, True, "run", 5.0),
                # The sprint hands back through a 2.8 s deceleration clip plus the
                # fade, so the tail has to be long enough to see it land.
                ("STOP RUN", 0.0, 0.0, False, None, 6.0),
            ]
        )
    return steps


def interpolate_qpos(previous, current, alpha, ball_slices):
    """Blend two states for display; the physics still advances at 30 Hz."""

    out = (1.0 - alpha) * previous + alpha * current
    for sl in [slice(3, 7), *ball_slices]:
        quat = out[sl]
        norm = np.linalg.norm(quat)
        if norm > 1e-8:
            out[sl] = quat / norm
    return out


def summarize(rows, controller, phases, spawn=False):
    a = np.asarray(rows)
    attempts = []
    for event in controller.events:
        if event["event"] != "skill_start":
            continue
        name, start = event["skill"], event["step"]
        # A chained skill (run_accel -> run -> run_decel) returns to locomotion
        # under the exit clip's name, so match the next return after the start.
        ends = [
            e
            for e in controller.events
            if e["event"] == "locomotion_return" and e["step"] > start
        ]
        end = ends[0]["step"] if ends else len(a) - 1
        block = a[start : min(len(a), end + 1)]
        tail = a[min(len(a) - 1, end + 30) : min(len(a), end + 60)]
        if len(tail) == 0:
            tail = a[-15:]
        landed = bool(np.mean(tail[:, 6]) > 0.65 and np.mean(tail[:, 17]) > 0.75)
        features = {
            "min_up": float(block[:, 17].min()),
            "max_pelvis_height": float(block[:, 6].max()),
            "max_foot_height": float(block[:, 18:20].max()),
            "yaw_span": float(np.ptp(np.unwrap([yaw_of(q) for q in block[:, 7:11]]))),
            "mean_planar_speed": float(np.linalg.norm(block[:, 11:13], axis=1).mean()),
        }
        visible = True
        if name == "run":
            visible = features["mean_planar_speed"] > 1.2
        if name == "spinkick":
            visible = features["max_foot_height"] > 0.65 and features["yaw_span"] > 2.0
        if name in ("backflip", "cartwheel"):
            visible = features["min_up"] < -0.5
        attempts.append(
            {
                "skill": name,
                "start_step": start,
                "return_step": end,
                "returned": bool(ends),
                "landed": landed,
                "motion_visible": visible,
                "features": features,
                "passed": bool(ends) and landed and visible,
            }
        )
    return {
        "steps": len(rows),
        "seconds": len(rows) / 30,
        "manual_resets": 0,
        "events": controller.events,
        "skills": attempts,
        "passed": bool(attempts) and all(s["passed"] for s in attempts),
        "entry": "spawn+immediate" if spawn else "continuous handoff",
        "protocol": (
            "One physical avatar. With --spawn each skill seats the avatar in its "
            "reference start state and starts the clip immediately (skill_spawn "
            "event); this is a demonstration entry, not a seamless handoff. "
            "Without --spawn the avatar is handed over continuously, which fails "
            "because the entry velocity error is far outside the training "
            "initial-state distribution. Expert inference reads "
            "coordinate-transformed copies only. Features are supplemental, not a "
            "substitute for official imitation playback and video review."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["viewer", "evaluate", "demo"], default="viewer"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("workspaces/humanoid-skills/manifest.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("workspaces/humanoid-skills/controller")
    )
    parser.add_argument("--record", type=Path)
    parser.add_argument("--probe", choices=["run", "spinkick", "backflip", "cartwheel"])
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Display rate. The physics stays at 30 Hz; higher rates render "
        "interpolated states between two simulation steps.",
    )
    parser.add_argument("--hold-frames", type=int, default=0)
    parser.add_argument("--settle-steps", type=int, default=0)
    parser.add_argument("--settle-forward", type=float, default=0.4)
    parser.add_argument("--return-fade", type=int, default=15)
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Seat the avatar in each skill's reference start state and start the "
        "clip immediately. Continuous handoff is not possible today: the entry "
        "velocity error is two orders of magnitude outside the training "
        "initial-state distribution.",
    )
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    configure_process()
    prepare_environment_runtime()
    manifest = json.loads(args.manifest.read_text())
    if args.probe:
        # Keep the transition clips the probed skill chains through, otherwise
        # a probe silently measures the spawn path instead of the real chain.
        chain = manifest.get("run_chain") or {}
        keep = {args.probe}
        if args.probe == "run":
            keep.update(
                name
                for name in (chain.get("entry"), chain.get("exit"))
                if name in manifest["skills"]
            )
        manifest["skills"] = {
            name: path for name, path in manifest["skills"].items() if name in keep
        }
    controller = HumanoidSkillsController(
        manifest,
        force_spawn=args.spawn,
        skip_prepare=args.spawn,
        hold_frames=args.hold_frames,
        settle_steps=args.settle_steps,
        settle_forward=args.settle_forward,
        return_fade=args.return_fade,
    )
    env = controller.raw
    phases = scenario(controller, args.probe)
    durations = [round(p[5] * 30) for p in phases]
    interactive = args.mode == "viewer"
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = 960, 720
    data = mujoco.MjData(env.model)
    renderer = (
        mujoco.Renderer(env.model, height=720, width=960)
        if args.record or interactive
        else None
    )
    camera = mujoco.MjvCamera()
    camera.distance = 4.0
    camera.azimuth = 135
    camera.elevation = -15
    foot_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, s + "_foot")
        for s in ["right", "left"]
    ]
    writer = None
    if args.record:
        import imageio.v2 as imageio

        args.record.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(args.record), fps=args.fps, codec="libx264", quality=8, macro_block_size=1
        )
    # The physics stays at 30 Hz; a higher display rate is reached by rendering
    # interpolated states between two simulation steps.
    sub_frames = max(1, round(args.fps / 30))
    ball_slices = [
        slice(int(env.model.jnt_qposadr[j]), int(env.model.jnt_qposadr[j]) + 4)
        for j in range(env.model.njnt)
        if env.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL
    ]
    prev_q = None

    def draw(state, label):
        camera.lookat[:] = state.xpos[1] + [0, 0, 0.3]
        renderer.update_scene(state, camera=camera)
        image = renderer.render()
        for y, text in [
            (
                32,
                f"{label} | {controller.mode}: {controller.active or 'locomotion'}",
            ),
            (
                62,
                "WASD  Shift+W: run  3/J: kick  4/K: flip  5/L: cartwheel  R: reset  Esc: exit",
            ),
        ]:
            cv2.putText(
                image,
                text,
                (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )
        if writer:
            writer.append_data(image)
        if interactive:
            cv2.imshow(title, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    title = "InstantMimic - Five Skills"
    if interactive:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    user32 = ctypes.windll.user32 if interactive else None
    if user32:
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        user32.GetWindowThreadProcessId.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
    previous, rows, frame, selected_run = set(), [], 0, False
    start = time.perf_counter()
    print(
        "WASD: walk/steer | Shift+W or 2: run | 1: walk | 3/J: spinkick | 4/K: backflip | 5/L: cartwheel | R: reset | Esc: exit",
        flush=True,
    )
    print(
        "EXPERT_FRAMES",
        {k: v.frames for k, v in controller.experts.items()},
        flush=True,
    )
    try:
        with torch.no_grad():
            while True:
                tick = time.perf_counter()
                if args.max_seconds and tick - start >= args.max_seconds:
                    break
                if interactive:
                    event = cv2.waitKey(1) & 0xFF
                    if (
                        event == 27
                        or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                    pid = ctypes.c_ulong()
                    user32.GetWindowThreadProcessId(
                        user32.GetForegroundWindow(), ctypes.byref(pid)
                    )
                    focused = pid.value == os.getpid()
                    keys = {
                        k
                        for k in "WASD12345JKLR"
                        if focused
                        and (
                            user32.GetAsyncKeyState(ord(k)) & 0x8001
                            or event in (ord(k), ord(k.lower()))
                        )
                    }
                    pressed = keys - previous
                    previous = keys
                    if "R" in pressed:
                        controller.reset()
                    if "1" in pressed:
                        selected_run = False
                    if "2" in pressed:
                        selected_run = True
                    for shortcut, skill in [
                        ("3", "spinkick"),
                        ("J", "spinkick"),
                        ("4", "backflip"),
                        ("K", "backflip"),
                        ("5", "cartwheel"),
                        ("L", "cartwheel"),
                    ]:
                        if shortcut in pressed:
                            print(
                                "SKILL_REQUEST",
                                skill,
                                controller.request(skill),
                                flush=True,
                            )
                    forward, yaw = command_from_keys(keys)
                    run = selected_run or bool(
                        focused and user32.GetAsyncKeyState(16) & 0x8000
                    )
                    phase = -1
                    label = "RUN" if run else "WALK"
                else:
                    if frame >= sum(durations):
                        break
                    phase, offset = 0, frame
                    while offset >= durations[phase]:
                        offset -= durations[phase]
                        phase += 1
                    label, forward, yaw, run, trigger, _ = phases[phase]
                    if offset == 0 and trigger:
                        controller.request(trigger)
                q, v = controller.step(forward, yaw, run)
                if renderer and sub_frames > 1 and prev_q is not None:
                    for sub in range(1, sub_frames):
                        data.qpos[:] = interpolate_qpos(
                            prev_q, q, sub / sub_frames, ball_slices
                        )
                        mujoco.mj_forward(env.model, data)
                        draw(data, label)
                        if interactive:
                            cv2.waitKey(1)
                            time.sleep(
                                max(0.0, 1 / args.fps - (time.perf_counter() - tick))
                            )
                            tick = time.perf_counter()
                prev_q = q.copy()
                data.qpos[:], data.qvel[:] = q, v
                mujoco.mj_forward(env.model, data)
                matrix = data.xmat[1].reshape(3, 3)
                feet = [
                    data.geom_xpos[g, 2]
                    - np.abs(data.geom_xmat[g].reshape(3, 3)[2])
                    @ env.model.geom_size[g]
                    for g in foot_ids
                ]
                mode = {
                    "walk": 0,
                    "brake": 1,
                    "prepare": 2,
                    "execute": 3,
                    "return": 4,
                    "hold": 5,
                    "recover": 6,
                    "spawn_blend": 7,
                }[controller.mode]
                rows.append(
                    [
                        frame / 30,
                        phase,
                        mode,
                        forward,
                        *q[:7],
                        *v[:6],
                        matrix[2, 2],
                        *feet,
                    ]
                )
                if frame % 90 == 0:
                    print(
                        f"{frame / 30:.1f}s {label} {controller.mode}/{controller.active} h={q[2]:.2f} up={matrix[2, 2]:+.2f} speed={np.linalg.norm(v[:2]):.2f}",
                        flush=True,
                    )
                if renderer:
                    draw(data, label)
                frame += 1
                if interactive:
                    time.sleep(max(0.0, 1 / args.fps - (time.perf_counter() - tick)))
    finally:
        if writer:
            writer.close()
        if renderer:
            renderer.close()
        if interactive:
            cv2.destroyAllWindows()
        controller.close()
    if rows and not interactive:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.output_dir / "states.csv",
            rows,
            delimiter=",",
            header="time,segment,mode,command_v,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz,up,right_sole,left_sole",
            comments="",
        )
        result = summarize(rows, controller, phases, args.spawn)
        (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
        for name, (launch_q, launch_v) in controller.launch_states.items():
            np.savez(args.output_dir / (name + "-launch.npz"), qpos=launch_q, qvel=launch_v)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
