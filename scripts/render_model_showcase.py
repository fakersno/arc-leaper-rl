"""Record a synchronized flat-ground showcase for several Leaper policies.

The script drives each policy with the same manual command sequence, renders
every physics control tick with the project viewer and muxes a side-by-side
video plus a storyboard image. Outputs go to --out.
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
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_leaper import render_frame, renderer_setup

# (duration_s, forward_m_s, yaw_rad_s)
SEQUENCE = [
    (1.0, 0.0, 0.0),
    (2.5, 1.5, 0.0),
    (1.5, 1.5, 0.42),
    (2.5, 3.5, 0.0),
    (1.0, 3.5, -0.30),
    (0.8, 0.8, 0.0),
    (1.2, 0.0, 0.0),
    (1.5, -1.2, 0.0),
]
FPS = 30.0
STORY_TIMES = (0.8, 2.9, 4.3, 6.4, 8.1, 11.2)


def command_at(t, sequence=SEQUENCE):
    cursor = 0.0
    for duration, forward, yaw in sequence:
        cursor += duration
        if t < cursor:
            return forward, yaw
    return 0.0, 0.0


def record(checkpoint, label, seconds, *, foot_loads=False, sequence=SEQUENCE, menu9=False):
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, use_cuda_graph=True
    )
    cfg = artifact.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = "data/leaper/terrain/live_flat.xml"
        cfg.terrain_family = 0
        cfg.episode_length_s = 120.0
        cfg.pounce_prob = 0.0
        if foot_loads:
            cfg.record_leap = True
            if menu9:
                cfg.predator_stride = 1.65
                cfg.scale_swing = True
            else:
                cfg.push_prob = cfg.obs_noise_std = 0.0
                cfg.mass_range = cfg.friction_range = cfg.action_gain_range = 0.0
    env = gym.make(artifact.semantic_config.task, cfg=cfg)
    raw = env.unwrapped
    obs, _ = env.reset()
    agent = build_playback_agent_runtime(
        cfg=artifact.semantic_config,
        env=env,
        checkpoint_path=checkpoint,
        environment_cfg=cfg,
    ).agent
    action = torch.zeros((1, 12), device=raw.device)
    obs, _ = env.reset()
    if foot_loads:
        raw.set_spawn(-9, 0, 0)
        raw.set_command()
        obs, _ = env.reset()
        raw.phase.zero_()
    frames = []
    falls = False
    direct = bool(getattr(raw, "direct_control", False))
    steps = int(round(seconds * FPS))
    with torch.inference_mode():
        for step in range(steps):
            t = step / FPS
            forward, yaw = command_at(t, sequence)
            raw.set_command(forward, yaw, 0.0)
            raw._get_observations()
            agent.policy_mean_into(obs["policy"], action)
            obs, _, terminated, truncated, _ = env.step(action)
            q = raw.qpos[0].detach().cpu().numpy().astype(np.float64)
            v = raw.qvel[0].detach().cpu().numpy()
            w, x, y, z = q[3:7]
            cy = 1.0 - 2.0 * (y * y + z * z)
            sy = 2.0 * (w * z + x * y)
            vx = cy * v[0] + sy * v[1]
            up = 1.0 - 2.0 * (x * x + y * y)
            frames.append(
                dict(
                    t=t,
                    q=q,
                    loads=raw.leap_samples[:, 37:41].cpu().numpy().copy() if foot_loads else None,
                    vx=float(vx),
                    forward=forward,
                    yaw=yaw,
                    up=float(up),
                )
            )
            if bool(terminated.any()) and not falls:
                falls = True
                print(
                    f"[{label}] terminated at t={t:.2f}s (up={up:.2f})",
                    flush=True,
                )
                break
    env.close()
    return dict(label=label, checkpoint=str(checkpoint), direct=direct, falls=falls, frames=frames)


def draw_overlay(frame, policy_label, rec, idx, cell_w, cell_h, bar_h):
    frame = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    out = np.zeros((cell_h + bar_h, cell_w, 3), dtype=np.uint8)
    out[:bar_h] = (22, 24, 26)
    out[bar_h:] = frame
    row = rec["frames"][idx]
    tag = "direct joint targets | no IK in loop" if rec["direct"] else "IK reference + PPO residual"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, policy_label, (8, 16), font, 0.42, (240, 243, 238), 1, cv2.LINE_AA)
    cv2.putText(out, f"actual {row['vx']:+.2f} m/s", (cell_w - 122, 16), font, 0.40, (245, 225, 160), 1, cv2.LINE_AA)
    cv2.putText(out, tag, (8, 33), font, 0.36, (140, 205, 190), 1, cv2.LINE_AA)
    cv2.putText(out, f"cmd {row['forward']:+.1f} yaw {row['yaw']:+.2f} | t={row['t']:.1f}s", (cell_w - 232, 33), font, 0.36, (185, 192, 186), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("workspaces/model-showcase"))
    parser.add_argument("--seconds", type=float, default=sum(d for d, _, _ in SEQUENCE))
    parser.add_argument(
        "--entry",
        action="append",
        metavar="LABEL=PATH",
        help="Repeatable; defaults to three showcase policies.",
    )
    args = parser.parse_args()
    configure_process()
    prepare_environment_runtime()
    entries = args.entry or [
        "BEFORE | feral_field =data/leaper/policies/feral_field/checkpoints/agent_iter_150.pt",
        "NEW DEFAULT | endurance =data/leaper/policies/feral_endurance/checkpoints/agent_iter_74104.pt",
        "PURE | joint_native =data/leaper/policies/joint_native/checkpoints/agent_iter_3000.pt",
    ]
    parsed = []
    for item in entries:
        label, path = item.rsplit("=", 1)
        parsed.append((label.strip(), Path(path.strip())))

    records = []
    for label, checkpoint in parsed:
        print(f"record {label}: {checkpoint}", flush=True)
        records.append(record(checkpoint, label, args.seconds))
    args.out.mkdir(parents=True, exist_ok=True)
    count = min(len(r["frames"]) for r in records)
    cell_w, cell_h, bar_h = 480, 360, 42
    bundle = renderer_setup()
    writer = imageio.get_writer(
        str(args.out / "compare.mp4"), fps=FPS, codec="libx264", quality=8, macro_block_size=1
    )
    story_i = [min(count - 1, int(round(t * FPS))) for t in STORY_TIMES]
    story_cache = {}
    try:
        for i in range(count):
            cells = []
            for rec in records:
                row = rec["frames"][i]
                frame = render_frame(
                    bundle,
                    row["q"],
                    f"cmd {row['forward']:+.2f} m/s | yaw {row['yaw']:+.2f} rad/s",
                    row["t"],
                    title="LEAPER locomotion | flat ground",
                )
                cell = draw_overlay(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), rec["label"], rec, i, cell_w, cell_h, bar_h)
                cells.append(cell)
                if i in story_i:
                    story_cache[(rec["label"], i)] = cell
            joined = np.hstack(cells)
            writer.append_data(cv2.cvtColor(joined, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()
        bundle[-1].close()

    rows = [
        np.hstack([story_cache[(rec["label"], i)] for rec in records]) for i in story_i
    ]
    storyboard = np.vstack(rows)
    cv2.imwrite(str(args.out / "storyboard.jpg"), storyboard, [cv2.IMWRITE_JPEG_QUALITY, 90])

    summary = {
        "seconds": args.seconds,
        "fps": FPS,
        "frames": count,
        "policies": [
            {
                "label": rec["label"],
                "checkpoint": rec["checkpoint"],
                "direct_control": rec["direct"],
                "fell": rec["falls"],
                "recorded_steps": len(rec["frames"]),
                "mean_forward_walk": float(np.mean([f["vx"] for f in rec["frames"] if f["forward"] == 1.5])),
                "mean_forward_trot": float(np.mean([f["vx"] for f in rec["frames"] if f["forward"] == 3.5])),
                "mean_forward_reverse": float(np.mean([f["vx"] for f in rec["frames"] if f["forward"] < 0])),
                "min_upright": float(min(f["up"] for f in rec["frames"])),
            }
            for rec in records
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
