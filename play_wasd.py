"""Run the learned policy with live WASD commands, or a bounded command test."""

import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.humanoid_wasd.control import DEMO_COMMANDS, command_from_keys
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--mode", choices=["viewer", "evaluate", "demo"], default="viewer"
    )
    parser.add_argument("--record", type=Path)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument(
        "--commands", type=Path, help="JSON list of [label, forward, yaw, seconds]"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("workspaces/wasd-natural")
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    commands = DEMO_COMMANDS
    if args.commands:
        commands = tuple(json.loads(args.commands.read_text(encoding="utf-8")))
        if not commands or any(len(c) != 4 or c[3] <= 0 for c in commands):
            raise ValueError(
                "Commands must contain nonempty, positive-duration segments"
            )
    if not args.checkpoint and not Path("workspaces/wasd/checkpoint.txt").is_file():
        parser.error("Humanoid checkpoint missing. Run play.cmd wasd for Leaper or pass --checkpoint.")
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else Path("workspaces/wasd/checkpoint.txt").read_text().strip()
    )
    checkpoint = Path(checkpoint).resolve()
    configure_process()
    prepare_environment_runtime()
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, seed=90210, use_cuda_graph=True
    )
    cfg = artifact.execution_config.env
    with open_dict(cfg):
        cfg.episode_length_s = 600.0
        cfg.preserve_sim_visual_assets = True
    env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)
    raw = env.unwrapped
    setup = build_playback_agent_runtime(
        cfg=artifact.semantic_config,
        env=env,
        checkpoint_path=checkpoint,
        environment_cfg=cfg,
    )
    agent = setup.agent
    raw.set_command()
    obs, _ = env.reset()
    actions = torch.zeros((1, raw.model.nu), device=raw.device)
    # Warm and capture the real step before the viewer opens or metrics begin.
    for _ in range(3):
        agent.policy_mean_into(obs["policy"], actions)
        obs, _, _, _, _ = env.step(actions)
    raw.set_command()
    obs, _ = env.reset()
    torch.cuda.synchronize()
    print(
        "W/S: forward/backward   A/D: turn   Shift: fast   Ctrl: slow   release: stop   RESET button: restart   Esc: exit",
        flush=True,
    )
    print(
        "Only the humanoid window receives movement keys; the policy controls joints through physics.",
        flush=True,
    )

    import cv2
    import mujoco

    interactive = args.mode == "viewer"
    window_name = "InstantMimic - WASD Humanoid"
    data = mujoco.MjData(raw.model)
    foot_ids = [
        mujoco.mj_name2id(raw.model, mujoco.mjtObj.mjOBJ_GEOM, side + "_foot")
        for side in ("right", "left")
    ]
    quality_samples = []
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.5, 135, -18
    if args.record or interactive:
        raw.model.vis.global_.offwidth = 960
        raw.model.vis.global_.offheight = 720
    renderer = (
        mujoco.Renderer(raw.model, height=720, width=960)
        if args.record or interactive
        else None
    )
    writer = None
    if args.record:
        import imageio.v2 as imageio

        args.record.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(args.record), fps=30, codec="libx264", quality=8, macro_block_size=1
        )
    if interactive:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    ui = {"reset": False}

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and 820 <= x <= 940 and 10 <= y <= 45:
            ui["reset"] = True

    if interactive:
        cv2.setMouseCallback(window_name, mouse_callback)
    samples, falls, frame = [], 0, 0
    steps_per_segment = [round(c[3] / raw.step_dt) for c in commands]
    total_steps = sum(steps_per_segment)
    user32 = ctypes.windll.user32 if args.mode == "viewer" else None
    if user32:
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        user32.GetWindowThreadProcessId.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
    start = time.perf_counter()
    recent_keys = {}
    previous_label = ""
    reset_was_down = False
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
                        or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                    process = ctypes.c_ulong()
                    user32.GetWindowThreadProcessId(
                        user32.GetForegroundWindow(), ctypes.byref(process)
                    )
                    focused = process.value == os.getpid()
                    if focused and user32.GetAsyncKeyState(27) & 0x8001:
                        break
                    for key in "WASD":
                        state = user32.GetAsyncKeyState(ord(key)) if focused else 0
                        if focused and (
                            state & 0x8001 or event in (ord(key), ord(key.lower()))
                        ):
                            recent_keys[key] = tick
                    keys = {
                        key
                        for key in "WASD"
                        if focused and tick - recent_keys.get(key, -100) < 0.12
                    }
                    speed_mode = "normal"
                    if focused and user32.GetAsyncKeyState(16) & 0x8000:
                        speed_mode = "fast"
                    if focused and user32.GetAsyncKeyState(17) & 0x8000:
                        speed_mode = "slow"
                    forward, yaw = command_from_keys(keys, speed_mode=speed_mode)
                    label = "+".join(sorted(keys)) or "STOP"
                    if "W" in keys or "S" in keys:
                        label += " / " + speed_mode.upper()
                    segment = -1
                    if label != previous_label:
                        print(
                            f"KEY_COMMAND {label} forward={forward:+.1f} yaw={yaw:+.1f}",
                            flush=True,
                        )
                        previous_label = label
                    reset_down = focused and bool(
                        event in (ord("r"), ord("R"))
                        or user32.GetAsyncKeyState(82) & 0x8001
                    )
                    if ui["reset"] or (reset_down and not reset_was_down):
                        obs, _ = env.reset()
                        print("RESET_BY_KEY", flush=True)
                        ui["reset"] = False
                    reset_was_down = reset_down
                else:
                    if frame >= total_steps:
                        break
                    segment, remaining = 0, frame
                    while remaining >= steps_per_segment[segment]:
                        remaining -= steps_per_segment[segment]
                        segment += 1
                    label, forward, yaw, _ = commands[segment]
                raw.set_command(forward=forward, yaw=yaw)
                # Refresh command observations immediately, before inference.
                raw._get_observations()
                agent.policy_mean_into(obs["policy"], actions)
                obs, _, terminated, _, _ = env.step(actions)
                wp.synchronize()
                q, v = raw.qpos[0].cpu().numpy(), raw.qvel[0].cpu().numpy()
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, q[3:7].astype(np.float64))
                local_v = rotation.reshape(3, 3).T @ v[:3]
                fell = bool(terminated.item())
                falls += int(fell)
                samples.append(
                    [
                        frame * raw.step_dt,
                        segment,
                        forward,
                        yaw,
                        float(local_v[0]),
                        float(local_v[1]),
                        float(v[5]),
                        float(q[2]),
                        int(fell),
                    ]
                )
                if args.diagnostics or renderer is not None:
                    data.qpos[:] = q
                    data.qvel[:] = v
                    mujoco.mj_forward(raw.model, data)
                if args.diagnostics:
                    feet = []
                    for geom in foot_ids:
                        matrix = data.geom_xmat[geom].reshape(3, 3)
                        sole = (
                            data.geom_xpos[geom, 2]
                            - np.abs(matrix[2]) @ raw.model.geom_size[geom]
                        )
                        velocity = np.empty(6)
                        mujoco.mj_objectVelocity(
                            raw.model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0
                        )
                        feet.extend([float(sole), float(np.linalg.norm(velocity[3:5]))])
                    quality_samples.append([*feet, float(v[3]), float(v[4])])
                if frame % 120 == 0:
                    print(
                        f"{frame * raw.step_dt:5.1f}s {label:18s} vx={local_v[0]:+.2f} yaw={v[5]:+.2f} falls={falls}",
                        flush=True,
                    )
                if renderer is not None:
                    camera.lookat[:] = data.xpos[1] + [0, 0, 0.35]
                    renderer.update_scene(data, camera=camera)
                    image = renderer.render()
                    cv2.putText(
                        image,
                        f"{label} | target v={forward:+.1f} yaw={yaw:+.1f}",
                        (25, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        image,
                        f"actual v={local_v[0]:+.2f} yaw={v[5]:+.2f} | falls={falls}",
                        (25, 72),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )
                    if interactive:
                        cv2.putText(
                            image,
                            "W/S: move  A/D: turn  Shift: fast  Ctrl: slow  release: brake  RESET  Esc: exit",
                            (20, 690),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            1,
                        )
                        cv2.rectangle(image, (820, 10), (940, 45), (50, 80, 110), -1)
                        cv2.putText(
                            image,
                            "RESET",
                            (845, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                        )
                        cv2.imshow(window_name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    if writer:
                        writer.append_data(image)
                frame += 1
                if interactive:
                    time.sleep(max(0.0, raw.step_dt - (time.perf_counter() - tick)))
    finally:
        if writer:
            writer.close()
        if renderer:
            renderer.close()
        if interactive:
            cv2.destroyAllWindows()
        env.close()
    if samples and args.mode != "viewer":
        rows = np.asarray(samples)
        segments = []
        for i, (label, forward, yaw, _) in enumerate(commands):
            block = rows[rows[:, 1] == i]
            if not len(block):
                continue
            tail = block[-60:]
            actual_v, actual_yaw = float(tail[:, 4].mean()), float(tail[:, 6].mean())
            lateral = float(np.abs(tail[:, 5]).mean())
            planar_speed = float(np.linalg.norm(tail[:, 4:6], axis=1).mean())
            passed = (
                abs(actual_v - forward) < 0.3
                and abs(actual_yaw - yaw) < 0.35
                and lateral < 0.3
                and (abs(forward) > 0.01 or planar_speed < 0.25)
                and not block[:, 8].any()
            )
            segments.append(
                {
                    "label": label,
                    "command_forward": forward,
                    "command_yaw": yaw,
                    "mean_forward_last_2s": actual_v,
                    "mean_yaw_last_2s": actual_yaw,
                    "mean_abs_lateral_last_2s": lateral,
                    "mean_planar_speed_last_2s": planar_speed,
                    "passed": bool(passed),
                }
            )
        result = {
            "checkpoint": checkpoint.relative_to(root).as_posix(),
            "reference_motion": hasattr(raw, "reference_target"),
            "steps": frame,
            "simulated_seconds": frame * raw.step_dt,
            "falls": falls,
            "segments": segments,
            "passed": falls == 0
            and len(segments) == len(commands)
            and all(s["passed"] for s in segments),
        }
        out = args.output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if quality_samples:
            quality = np.asarray(quality_samples)
            locomotion = (np.abs(rows[:, 2]) > 0.15) | (np.abs(rows[:, 3]) > 0.15)
            stable = np.ones(len(rows), dtype=bool)
            for i in range(len(rows)):
                if i < 30 or rows[i, 1] != rows[max(0, i - 30), 1] or rows[i, 8]:
                    stable[i] = False
            selected = locomotion & stable
            heights = quality[selected][:, [0, 2]]
            speeds = quality[selected][:, [1, 3]]
            contact = heights < 0.015
            angular = np.column_stack((quality[:, 4:6], rows[:, 6]))
            acceleration = np.diff(angular, axis=0) / raw.step_dt
            result["motion_quality"] = {
                "stance_foot_planar_speed_mean": float(speeds[contact].mean())
                if contact.any()
                else None,
                "stance_foot_slide_fraction_over_0_1ms": float(
                    (speeds[contact] > 0.1).mean()
                )
                if contact.any()
                else None,
                "foot_clearance_95_percentile_m": np.percentile(
                    heights, 95, axis=0
                ).tolist()
                if len(heights)
                else [],
                "double_support_fraction": float((contact[:, 0] & contact[:, 1]).mean())
                if len(heights)
                else None,
                "root_angular_acceleration_rms": float(
                    np.sqrt(np.mean(acceleration[selected[1:]] ** 2))
                )
                if selected[1:].any()
                else None,
                "scope": "supplied command sequence; excludes first second of each segment; geometric contact proxy below 15mm, not contact-force measurement",
            }
            np.savetxt(
                out / "foot-diagnostics.csv",
                np.column_stack((rows[:, 0], quality)),
                delimiter=",",
                header="time,right_sole_z,right_planar_speed,left_sole_z,left_planar_speed,root_roll_velocity,root_pitch_velocity",
                comments="",
            )
        np.savetxt(
            out / "evaluation.csv",
            rows,
            delimiter=",",
            header="time,segment,cmd_v,cmd_yaw,vx,vy,yaw,height,fall",
            comments="",
        )
        (out / "evaluation.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
