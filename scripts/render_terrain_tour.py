"""Render the latest Leaper policy across every complex validation terrain.

For each terrain family in the validation atlas both policies receive the same
spawn, heading correction and 2.2 m/s command for 180 control steps (6 s), the
same lane protocol as ``scripts/score_feral.py``, then decelerate to a stop.
Outputs one side-by-side video, a per-terrain overview image and a summary.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS, PATCH, emit, make_atlas
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_leaper import render_frame, renderer_setup

FPS = 30.0
STOP_STEPS = 18
LEVEL = 1
DIFFICULTIES = (0.7, 0.9, 1.0)
OVERVIEW_STEP = 120


def quat_yaw(q):
    w, x, y, z = q[3:7]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def forward_speed(q, v):
    w, x, y, z = q[3:7]
    cy = 1.0 - 2.0 * (y * y + z * z)
    sy = 2.0 * (w * z + x * y)
    return float(cy * v[0] + sy * v[1])


def upright(q):
    x, y = q[4], q[5]
    return float(1.0 - 2.0 * (x * x + y * y))


def record_policy(label, checkpoint, atlas, args):
    artifact = load_artifact_playback_runtime(checkpoint, num_envs=1, use_cuda_graph=True)
    cfg = artifact.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(atlas.resolve())
        cfg.episode_length_s = 120.0
        cfg.pounce_prob = 0.0
        cfg.scale_swing = False
    env = gym.make(artifact.semantic_config.task, cfg=cfg)
    raw = env.unwrapped
    raw.set_command(0.0, 0.0, 0.0)
    obs, _ = env.reset()
    agent = build_playback_agent_runtime(
        cfg=artifact.semantic_config,
        env=env,
        checkpoint_path=checkpoint,
        environment_cfg=cfg,
    ).agent
    action = torch.zeros((1, 12), device=raw.device)
    direct = bool(getattr(raw, "direct_control", False))
    result = dict(label=label, checkpoint=str(checkpoint), direct=direct, kinds={})
    with torch.inference_mode():
        for kind in range(1, len(KINDS)):
            start_x = (kind - 4) * PATCH - 14.0
            start_y = (LEVEL - 1) * PATCH
            raw.set_spawn(start_x, start_y, 0.0)
            obs, _ = env.reset()
            steps = []
            rate = 0.0
            alive = True
            fell_at = None
            for step in range(args.steps + STOP_STEPS):
                if step < args.steps:
                    speed = args.speed
                    yaw_err = -quat_yaw(raw.qpos[0].detach().cpu().numpy())
                    yaw_err = (yaw_err + np.pi) % (2.0 * np.pi) - np.pi
                    target = float(np.clip(1.5 * yaw_err, -0.32, 0.32))
                    rate += float(np.clip(target - rate, -0.14, 0.14))
                else:
                    speed = 0.0
                    rate += float(np.clip(0.0 - rate, -0.14, 0.14))
                raw.set_command(speed, rate, 0.0)
                raw._get_observations()
                agent.policy_mean_into(obs["policy"], action)
                obs, _, terminated, truncated, _ = env.step(action)
                q = raw.qpos[0].detach().cpu().numpy().astype(np.float64)
                v = raw.qvel[0].detach().cpu().numpy()
                up = upright(q)
                if step < args.steps and alive:
                    if bool(terminated.any()) or bool(truncated.any()) or up <= 0.0:
                        alive = False
                        fell_at = step / FPS
                steps.append(
                    dict(
                        t=step / FPS,
                        q=q.copy(),
                        vx=forward_speed(q, v),
                        cmd=speed,
                        up=up,
                        alive=alive,
                    )
                )
                if alive and up < 0.45:
                    alive = False
                    fell_at = step / FPS
            end = steps[args.steps - 1]
            dx = end["q"][0] - start_x
            dy = abs(end["q"][1] - start_y)
            passed = bool(
                alive and end["up"] > 0.8 and dx > args.speed * 4.2 and dy < 5.0
            )
            warm = [s["vx"] for s in steps[15 : args.steps]]
            result["kinds"][KINDS[kind]] = dict(
                kind=int(kind),
                passed=passed,
                alive=bool(alive),
                fell_at=fell_at,
                dx=float(dx),
                dy=float(dy),
                min_up=float(min(s["up"] for s in steps[: args.steps])),
                mean_actual_speed=float(np.mean(warm)),
                steps=steps,
            )
            print(
                f"[{label}] {KINDS[kind]:11s} pass={passed} alive={alive} dx={dx:+.2f} dy={dy:.2f} speed={np.mean(warm):.2f}",
                flush=True,
            )
    env.close()
    return result


def overlay(cell, label, tag, terrain, rec, idx, step_info, cell_w, cell_h, bar_h, failed):
    frame = cv2.resize(cell, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    out = np.zeros((cell_h + bar_h, cell_w, 3), dtype=np.uint8)
    out[:bar_h] = (22, 24, 26)
    out[bar_h:] = frame
    font = cv2.FONT_HERSHEY_SIMPLEX
    accent = (120, 220, 150) if not failed else (90, 110, 240)
    cv2.putText(out, f"{terrain}  |  {label}", (8, 16), font, 0.42, accent, 1, cv2.LINE_AA)
    cv2.putText(out, tag, (8, 33), font, 0.36, (150, 205, 190), 1, cv2.LINE_AA)
    cv2.putText(
        out,
        f"actual {step_info['vx']:+.2f} m/s  (cmd {step_info['cmd']:+.1f})",
        (cell_w - 200, 16),
        font,
        0.38,
        (245, 225, 160),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"t={step_info['t']:.1f}s  up {step_info['up']:.2f}",
        (cell_w - 200, 33),
        font,
        0.36,
        (185, 192, 186),
        1,
        cv2.LINE_AA,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("workspaces/terrain-tour"))
    parser.add_argument("--seed", type=int, default=114619)
    parser.add_argument("--speed", type=float, default=2.2)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument(
        "--entry",
        action="append",
        metavar="LABEL=PATH",
        help="Repeatable policy entries; defaults to endurance default vs joint_native.",
    )
    args = parser.parse_args()
    configure_process()
    prepare_environment_runtime()

    atlas = Path(f"data/leaper/terrain/validation_{args.seed}.xml")
    if not atlas.is_file():
        emit(make_atlas(args.seed, DIFFICULTIES), atlas)

    entries = args.entry or [
        "DEFAULT endurance =data/leaper/policies/feral_endurance/checkpoints/agent_iter_74104.pt",
        "LATEST joint_native =data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt",
    ]
    parsed = [(label.strip(), Path(path.strip())) for item in entries for label, path in [item.rsplit("=", 1)]]
    results = [record_policy(label, ckpt, atlas, args) for label, ckpt in parsed]

    args.out.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, bar_h = 640, 480, 42
    frames = []
    bundle = renderer_setup(str(atlas), terrain_lod=True)
    overview = []
    try:
        for kind in range(1, len(KINDS)):
            name = KINDS[kind]
            per_policy = []
            for res in results:
                rec = res["kinds"][name]
                cells = []
                for step in rec["steps"]:
                    frame = render_frame(
                        bundle,
                        step["q"],
                        f"{name} (seed {args.seed}, difficulty {DIFFICULTIES[LEVEL]:.1f})",
                        step["t"],
                        title="LEAPER terrain tour | " + res["label"],
                    )
                    tag = (
                        "direct joint targets | no IK in loop"
                        if res["direct"]
                        else "IK reference + PPO residual"
                    )
                    cells.append(
                        overlay(
                            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                            res["label"],
                            tag,
                            name,
                            rec,
                            step,
                            step,
                            cell_w,
                            cell_h,
                            bar_h,
                            rec["fell_at"] is not None,
                        )
                    )
                per_policy.append(cells)
            if kind == 1:
                for _ in range(8):
                    frames.append(np.hstack([cells[0] for cells in per_policy]))
            for i in range(len(per_policy[0])):
                frames.append(np.hstack([cells[i] for cells in per_policy]))
            # overview: latest policy mid-traverse cell
            overview.append(per_policy[-1][min(OVERVIEW_STEP, len(per_policy[-1]) - 1)])
    finally:
        bundle[-1].close()

    writer = imageio.get_writer(
        str(args.out / "terrain_tour.mp4"), fps=FPS, codec="libx264", quality=8, macro_block_size=1
    )
    for frame in frames:
        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    writer.close()
    grid = []
    for row_start in (0, 4):
        grid.append(np.hstack(overview[row_start : row_start + 4]))
    cv2.imwrite(str(args.out / "terrain_overview.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 92])

    summary = dict(
        seed=args.seed,
        speed=args.speed,
        steps=args.steps,
        level=LEVEL,
        difficulty=DIFFICULTIES[LEVEL],
        policies=[],
    )
    for res in results:
        summary["policies"].append(
            dict(
                label=res["label"],
                checkpoint=res["checkpoint"],
                direct_control=res["direct"],
                kinds={
                    k: {key: val for key, val in v.items() if key != "steps"}
                    for k, v in res["kinds"].items()
                },
                passed=int(sum(v["passed"] for v in res["kinds"].values())),
            )
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
