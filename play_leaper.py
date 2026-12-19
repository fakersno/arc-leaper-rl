"""Evaluate, render or interact with the trained Leaper; never puppets the root."""

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

COMMANDS = [
    ("STAND", 0.0, 0.0, 3.0),
    ("WALK", 0.5, 0.0, 8.0),
    ("STOP", 0.0, 0.0, 3.0),
    ("FAST", 0.9, 0.0, 6.0),
    ("LEFT", 0.5, 0.3, 6.0),
    ("RIGHT", 0.5, -0.3, 6.0),
    ("REVERSE", -0.35, 0.0, 5.0),
    ("STOP", 0.0, 0.0, 4.0),
]


def renderer_setup(model_path=None, terrain_lod=False):
    import mujoco

    path = str(Path(model_path or "data/leaper/leaper.xml").resolve())
    if terrain_lod:
        from instantmimic.rendering.leaper_lod import build

        model = build(path)
    else:
        model = mujoco.MjModel.from_xml_path(path)
    floor_material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "floor_mat")
    # One-metre checker squares make physical speed visible in a following camera.
    model.mat_texrepeat[floor_material] = [200, 200]
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance = 6.6
    camera.elevation = -15
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    option.geomgroup[5] = 0
    option.sitegroup[:] = 0
    renderer = mujoco.Renderer(model, height=720, width=960)
    return model, data, camera, option, renderer


def draw_cloud(scene, cloud):
    """Display cached world-space lidar hits without adding collision objects."""
    import mujoco

    size = np.full(3, 0.032)
    rotation = np.eye(3).ravel()
    color = np.array([0.08, 1.0, 0.86, 1.0], dtype=np.float32)
    for hit in cloud[cloud[:, 3] > 0]:
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, size,
                           hit[:3].astype(float), rotation, color)
        geom.emission = 0.8
        scene.ngeom += 1


def render_frame(
    bundle,
    q,
    caption="",
    elapsed=0.0,
    title="LEAPER / LEARNED LOCOMOTION",
    camera_z=None,
    camera_yaw=None,
    orbit=None,
    cloud=None,
):
    import cv2
    import mujoco

    model, data, camera, option, renderer = bundle
    from instantmimic.rendering.leaper_lod import update

    update(model, q)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    w, x, y, z = q[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    camera.lookat[:] = [q[0], q[1], q[2] if camera_z is None else camera_z]
    camera.azimuth = math.degrees(yaw if camera_yaw is None else camera_yaw) + 155
    if orbit is not None:
        orbit.apply(camera, yaw if camera_yaw is None else camera_yaw)
    renderer.update_scene(data, camera=camera, scene_option=option)
    if cloud is not None:
        draw_cloud(renderer.scene,cloud)
    frame = renderer.render().copy()
    cv2.rectangle(frame, (0, 0), (960, 70), (15, 22, 25), -1)
    cv2.putText(
        frame,
        title,
        (22, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 235, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{caption}   t={elapsed:.1f}s",
        (22, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 200, 190),
        1,
        cv2.LINE_AA,
    )
    return frame


def render_replay(path, out):
    import cv2
    import imageio.v2 as imageio
    from PIL import Image

    payload = np.load(path)
    velocity = payload["velocity"] if "velocity" in payload else None
    trace_path = path.parent / "trace.csv"
    if velocity is None and trace_path.exists():
        velocity = np.loadtxt(trace_path, delimiter=",", skiprows=1)[:, [4, 5, 7]]
    model_path = str(payload["model"]) if "model" in payload else None
    bundle = renderer_setup(model_path)
    out.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out / "leaper-walk.mp4"),
        fps=30,
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )
    images = []
    picks = set(np.linspace(0, len(payload["qpos"]) - 1, 8, dtype=int))
    try:
        for i, q in enumerate(payload["qpos"]):
            vx, yaw = payload["command"][i]
            actual = ""
            if velocity is not None:
                actual = f" | actual {velocity[i, 0]:+.2f} m/s"
            frame = render_frame(
                bundle,
                q,
                f"target {vx:+.2f} m/s{actual} | yaw {yaw:+.2f} rad/s",
                i / 30,
            )
            cv2.putText(
                frame,
                "Seeded terrain | real-time physics"
                if bundle[0].nhfield
                else "1 m floor grid | real-time physics",
                (22, 701),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (190, 210, 205),
                1,
                cv2.LINE_AA,
            )
            writer.append_data(frame)
            if i in picks:
                images.append(Image.fromarray(frame).resize((480, 360)))
        sheet = Image.new("RGB", (1920, 720))
        for i, img in enumerate(images):
            sheet.paste(img, ((i % 4) * 480, (i // 4) * 360))
        sheet.save(out / "storyboard.jpg")
    finally:
        writer.close()
        bundle[-1].close()
    cap = cv2.VideoCapture(str(out / "leaper-walk.mp4"))
    frames = 0
    while cap.read()[0]:
        frames += 1
    cap.release()
    if frames != len(payload["qpos"]):
        raise RuntimeError(
            f"Video decoded {frames} frames, expected {len(payload['qpos'])}"
        )
    print(json.dumps({"video": str(out / "leaper-walk.mp4"), "decoded_frames": frames}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", nargs="+")
    parser.add_argument(
        "--mode", choices=["evaluate", "viewer", "render"], default="viewer"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("workspaces/leaper/evaluation")
    )
    parser.add_argument("--replay", type=Path)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Zero learned residual, identical IK and physics",
    )
    parser.add_argument("--seed", type=int, default=90210)
    parser.add_argument(
        "--max-seconds", type=float, default=0.0, help="Optional viewer time limit"
    )
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--terrain-model", type=Path)
    parser.add_argument("--terrain-family", type=int, default=0)
    parser.add_argument("--yaw-gain", type=float)
    parser.add_argument("--static-idle", action="store_true")
    parser.add_argument("--spawn", nargs=3, type=float)
    parser.add_argument(
        "--agility",
        action="store_true",
        help="Measure command response and short-segment settling",
    )
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if args.mode == "render":
        render_replay(args.replay, args.output)
        return
    import gymnasium as gym
    import mujoco
    import torch
    import warp as wp
    from omegaconf import open_dict

    from instantmimic.bootstrap import configure_process, prepare_environment_runtime
    from instantmimic.play.config import load_artifact_playback_runtime
    from instantmimic.play.setup import (
        build_playback_agent_runtime,
        load_playback_checkpoint,
    )

    configure_process()
    prepare_environment_runtime()
    checkpoints = args.checkpoint or [
        Path("workspaces/leaper/checkpoint.txt").read_text().strip()
    ]
    artifact = load_artifact_playback_runtime(
        checkpoints[0], num_envs=1, seed=args.seed, use_cuda_graph=True
    )
    cfg = artifact.execution_config.env
    with open_dict(cfg):
        cfg.episode_length_s = 600.0
        if args.yaw_gain is not None:
            cfg.gait_yaw_gain = args.yaw_gain
        if args.static_idle:
            cfg.gait_static_idle = True
        if args.terrain_model:
            cfg.sim.mjcf_path = str(args.terrain_model.resolve())
            cfg.terrain_family = args.terrain_family
    env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)
    raw = env.unwrapped
    if args.spawn:
        raw.set_spawn(*args.spawn)
    agent = build_playback_agent_runtime(
        cfg=artifact.semantic_config,
        env=env,
        checkpoint_path=Path(checkpoints[0]),
        environment_cfg=cfg,
    ).agent
    action = torch.zeros((1, 12), device=raw.device)
    raw.set_command()
    obs, _ = env.reset()
    for _ in range(3):
        obs, *_ = env.step(action)
    if args.mode == "viewer":
        viewer(env, raw, agent, action, obs, args.max_seconds)
        return
    if args.commands:
        commands = json.loads(args.commands.read_text())
    elif "Run" in env.spec.id:
        commands = json.loads(Path("config/leaper/agility_commands.json").read_text())
    else:
        commands = COMMANDS
    args.agility = args.agility or "Run" in env.spec.id
    args.output.mkdir(parents=True, exist_ok=True)
    for checkpoint in checkpoints:
        if not args.baseline:
            load_playback_checkpoint(
                agent=agent, env=env, checkpoint_path=Path(checkpoint)
            )
        raw.set_command()
        raw.common_step_counter.zero_()
        obs, _ = env.reset(seed=args.seed)
        qlog = []
        cmdlog = []
        obslog = []
        actionlog = []
        rows = []
        segments = []
        falls = 0
        frame = 0
        with torch.inference_mode():
            for index, (label, forward, yaw, seconds) in enumerate(commands):
                seg = []
                for step in range(round(seconds / raw.step_dt)):
                    raw.set_command(forward=forward, yaw=yaw)
                    raw._get_observations()
                    obslog.append(obs["policy"][0].cpu().numpy().copy())
                    if args.baseline:
                        action.zero_()
                    else:
                        agent.policy_mean_into(obs["policy"], action)
                    actionlog.append(action[0].cpu().numpy().copy())
                    obs, rew, done, truncated, _ = env.step(action)
                    wp.synchronize()
                    q = raw.qpos[0].cpu().numpy().copy()
                    v = raw.qvel[0].cpu().numpy().copy()
                    rot = np.empty(9)
                    mujoco.mju_quat2Mat(rot, q[3:7].astype(np.float64))
                    local = rot.reshape(3, 3).T @ v[:3]
                    fell = int(done.item())
                    falls += fell
                    row = [
                        frame * raw.step_dt,
                        index,
                        forward,
                        yaw,
                        *local,
                        float(v[5]),
                        float(q[2]),
                        float(rot[8]),
                        fell,
                        float(rew.item()),
                    ]
                    rows.append(row)
                    seg.append(row)
                    qlog.append(q)
                    cmdlog.append([forward, yaw])
                    frame += 1
                tail_count = min(len(seg), 60)
                if args.agility:
                    tail_count = min(60, max(3, len(seg) // 4))
                tail = np.array(seg[-tail_count:])
                vx = float(tail[:, 4].mean())
                actual_yaw = float(tail[:, 7].mean())
                planar = float(np.linalg.norm(tail[:, 4:6], axis=1).mean())
                lateral = float(np.abs(tail[:, 5]).mean())
                passed = (
                    abs(vx - forward) < 0.25
                    and abs(actual_yaw - yaw) < 0.25
                    and lateral < 0.25
                    and sum(r[10] for r in seg) == 0
                )
                if forward == 0 and yaw == 0:
                    passed = passed and planar < 0.20
                response = None
                sample_array = np.array(seg)
                ready = (
                    (
                        np.abs(sample_array[:, 4] - forward)
                        < max(0.20, 0.15 * abs(forward))
                    )
                    & (np.abs(sample_array[:, 7] - yaw) < max(0.15, 0.20 * abs(yaw)))
                    & (np.abs(sample_array[:, 5]) < 0.25)
                )
                if forward == 0 and yaw == 0:
                    ready &= np.linalg.norm(sample_array[:, 4:6], axis=1) < 0.25
                for response_step in range(max(0, len(ready) - 2)):
                    if ready[response_step : response_step + 3].all():
                        response = (response_step + 1) * raw.step_dt
                        break
                segments.append(
                    dict(
                        label=label,
                        target_forward=forward,
                        target_yaw=yaw,
                        mean_forward=vx,
                        mean_yaw=actual_yaw,
                        mean_planar_speed=planar,
                        mean_absolute_lateral=lateral,
                        min_height=float(min(r[8] for r in seg)),
                        falls=sum(r[10] for r in seg),
                        passed=bool(passed),
                        response_seconds=response,
                    )
                )
        name = (
            "baseline"
            if args.baseline
            else Path(checkpoint).parent.parent.name + "_" + Path(checkpoint).stem
        )
        destination = args.output / name
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination / "replay.npz",
            qpos=np.array(qlog),
            command=np.array(cmdlog),
            observations=np.array(obslog),
            actions=np.array(actionlog),
            velocity=np.array(rows)[:, [4, 5, 7]],
            model=str(cfg.sim.mjcf_path),
            gait_yaw_gain=float(cfg.get("gait_yaw_gain", 1.0)),
            gait_static_idle=bool(cfg.get("gait_static_idle", False)),
        )
        with (destination / "trace.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "time",
                    "segment",
                    "target_forward",
                    "target_yaw",
                    "vx",
                    "vy",
                    "vz",
                    "yaw",
                    "height",
                    "up_z",
                    "fall",
                    "reward",
                ]
            )
            writer.writerows(rows)
        arr = np.array(rows)
        result = dict(
            checkpoint=str(checkpoint),
            checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            baseline=args.baseline,
            seed=args.seed,
            command_sequence=commands,
            controller_runtime=dict(
                gait_yaw_gain=float(cfg.get("gait_yaw_gain", 1.0)),
                gait_static_idle=bool(cfg.get("gait_static_idle", False)),
            ),
            model=str(cfg.sim.mjcf_path),
            seconds=frame * raw.step_dt,
            falls=falls,
            passed=all(s["passed"] for s in segments),
            forward_mae=float(np.abs(arr[:, 4] - arr[:, 2]).mean()),
            yaw_mae=float(np.abs(arr[:, 7] - arr[:, 3]).mean()),
            min_up=float(arr[:, 9].min()),
            observed_peak_forward=float(arr[:, 4].max()),
            response_measurement="First three consecutive 30Hz samples within max(0.20 m/s,15% target speed), max(0.15 rad/s,20% target yaw), lateral speed <0.25 m/s; stop also planar speed <0.25 m/s",
            mean_reward=float(arr[:, -1].mean()),
            segments=segments,
            control="IK foot reference + trained PPO joint residual; free physical root; no assist forces",
        )
        (destination / "evaluation.json").write_text(json.dumps(result, indent=2))
        print(
            "EVALUATION "
            + json.dumps(
                {
                    "output": str(destination),
                    **{
                        k: result[k]
                        for k in [
                            "passed",
                            "falls",
                            "forward_mae",
                            "yaw_mae",
                            "mean_reward",
                        ]
                    },
                }
            ),
            flush=True,
        )
    env.close()


def viewer(env, raw, agent, action, obs, max_seconds=0.0):
    import cv2
    import torch

    extreme_task = "Extreme" in env.spec.id
    terrain_task = "Terrain" in env.spec.id or extreme_task
    bundle = renderer_setup(
        raw.cfg.sim.mjcf_path if terrain_task else None, terrain_lod=extreme_task
    )
    fast_task = "Run" in env.spec.id
    window = (
        "Leaper - agile run | WASD | Shift sprint | R reset | Esc exit"
        if fast_task
        else "Leaper - learned walk | WASD | R reset | Esc exit"
    )
    if terrain_task:
        window = "Leaper - terrain | WASD | Shift faster | R reset | Esc exit"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    user32 = ctypes.windll.user32
    hwnd = None
    start = time.perf_counter()
    frames = 0
    heading_target = None
    terrain_was_moving = False
    try:
        with torch.inference_mode():
            while True:
                if max_seconds > 0 and time.perf_counter() - start >= max_seconds:
                    break
                tick = time.perf_counter()
                hwnd = user32.FindWindowW(None, window)
                keys = set()
                if hwnd and user32.GetForegroundWindow() == hwnd:
                    keys = {
                        k for k in "WASDR" if user32.GetAsyncKeyState(ord(k)) & 0x8000
                    }
                    if user32.GetAsyncKeyState(27) & 0x8000:
                        break
                speed = 0.7
                reverse = 0.35
                turn_rate = 0.35
                if fast_task:
                    speed = 4.5 if user32.GetAsyncKeyState(16) & 0x8000 else 3.5
                    reverse = 1.2
                    turn_rate = 0.65 if ("W" in keys or "S" in keys) else 1.2
                if terrain_task:
                    speed = 1.8 if user32.GetAsyncKeyState(16) & 0x8000 else 1.2
                    reverse = 0.7
                    turn_rate = 0.5
                if extreme_task:
                    speed = 9.0 if user32.GetAsyncKeyState(16) & 0x8000 else 3.0
                    reverse = speed
                forward = speed * ("W" in keys) - reverse * ("S" in keys)
                yaw = turn_rate * ("A" in keys) - turn_rate * ("D" in keys)
                if "R" in keys:
                    obs, _ = env.reset()
                    heading_target = None
                if terrain_task:
                    current = raw.qpos[0].cpu().numpy()
                    qw, qx, qy, qz = current[3:7]
                    current_heading = math.atan2(
                        2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)
                    )
                    moving = "W" in keys or "S" in keys
                    if (
                        heading_target is None
                        or "A" in keys
                        or "D" in keys
                        or not moving
                        or not terrain_was_moving
                    ):
                        heading_target = current_heading
                    elif moving:
                        error = math.atan2(
                            math.sin(heading_target - current_heading),
                            math.cos(heading_target - current_heading),
                        )
                        yaw = float(np.clip(1.5 * error, -0.6, 0.6))
                    terrain_was_moving = moving
                raw.set_command(forward, yaw)
                raw._get_observations()
                agent.policy_mean_into(obs["policy"], action)
                obs, *_ = env.step(action)
                q = raw.qpos[0].cpu().numpy()
                frame = render_frame(
                    bundle,
                    q,
                    f"WASD | R reset | target {forward:+.2f} | yaw {yaw:+.2f}",
                    time.perf_counter() - start,
                )
                cv2.imshow(window, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                frames += 1
                if cv2.waitKey(1) & 255 == 27:
                    break
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                time.sleep(max(0.0, raw.step_dt - (time.perf_counter() - tick)))
    finally:
        if extreme_task:
            from instantmimic.rendering.leaper_lod import release

            release(bundle[0])
        bundle[-1].close()
        cv2.destroyAllWindows()
        env.close()
        print(
            json.dumps(dict(viewer_frames=frames, elapsed=time.perf_counter() - start)),
            flush=True,
        )


if __name__ == "__main__":
    main()
