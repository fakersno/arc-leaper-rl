"""Compare the live policy on flat ground at 30 Hz, excluding 1.5 s startup."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS
from instantmimic.envs.leaper.tripod import LEGS
from instantmimic.play.config import load_artifact_playback_runtime
from play_leaper_live import (
    MotionPolicy,
    Steering,
    default_checkpoint,
    flat_clearance,
    run_speed,
)


def contact_speed(model, d, feet):
    slip = []
    for c in d.contact:
        if c.geom2 in feet or c.geom1 in feet:
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(
                model,
                d,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(c.geom2 if c.geom2 in feet else c.geom1),
                vel,
                0,
            )
            foot = int(c.geom2 if c.geom2 in feet else c.geom1)
            point = vel[3:] + np.cross(vel[:3], c.pos - d.geom_xpos[foot])
            slip.append(np.linalg.norm(point[:2]))
    return np.mean(slip) if slip else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--straight", type=Path, help="Straight policy paired with the turn checkpoint")
    p.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[0.0],
        help="0 selects live flat tuning",
    )
    p.add_argument("--yaw-gain", type=float, default=None)
    p.add_argument("--course-dir", type=Path, default=Path("data/leaper/terrain"))
    p.add_argument(
        "--all-snapshots",
        action="store_true",
        help="Capture two moving four-leg states per terrain",
    )
    p.add_argument("--kind", choices=KINDS, default="flat")
    p.add_argument(
        "--compare",
        type=Path,
        nargs="*",
        default=[],
        help="Additional V4-compatible checkpoints",
    )
    p.add_argument("--phases", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    p.add_argument("--speeds", nargs="+", type=float, default=None)
    p.add_argument(
        "--continuous", action="store_true", help="Chain speeds without resets"
    )
    p.add_argument("--jsonl", type=Path, help="Write one record per test segment")
    p.add_argument("--turn-test", action="store_true")
    p.add_argument("--legacy-turn", action="store_true")
    p.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Save mid-stride states for tripod recovery tests",
    )
    a = p.parse_args()
    if a.snapshot_dir:
        a.snapshot_dir.mkdir(parents=True, exist_ok=True)
    configure_process()
    prepare_environment_runtime()
    checkpoint = a.checkpoint or default_checkpoint()
    if a.jsonl:
        a.jsonl.parent.mkdir(parents=True, exist_ok=True)
        a.jsonl.write_text("", encoding="utf-8")
    if a.all_snapshots:
        if not a.snapshot_dir:
            p.error("--all-snapshots needs --snapshot-dir")
        for a.kind in KINDS:
            a.speeds = [1.5, 3.0 if a.kind == "mixed" else 3.5]
            a.phases = [0.0]
            evaluate(a, checkpoint)
        return
    for path in [checkpoint, *a.compare]:
        evaluate(a, path)


def evaluate(a, checkpoint):
    # Use each run bundle's gait and command kernels, even with matching tensor shapes.
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, use_cuda_graph=True
    )
    # Keep the first model's commands fixed for all comparisons.
    if a.speeds is None:
        easy = any(
            k in artifact.semantic_config.task
            for k in ("FeedbackEasy", "FeedbackModerate", "Mechanical")
        )
        run = run_speed(
            a.kind, 3.5, artifact.execution_config.env.get("contact_cost", False)
        )
        a.speeds = [1.5, run, -1.5] if easy else [3, 9, -3]
    action = torch.zeros((1, 12), device="cuda")

    kind = a.kind
    i = KINDS.index(kind)
    cfg = artifact.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str((a.course_dir / f"live_{kind}.xml").resolve())
        cfg.terrain_family = i
        cfg.scale_swing = kind == "flat" or any(a.scales)
        cfg.pounce_prob = 0.0
        cfg.episode_length_s = 600.0
        if "Feedback" in artifact.semantic_config.task:
            cfg.gait_yaw_gain = (
                a.yaw_gain if a.yaw_gain is not None else cfg.get("gait_yaw_gain", 6.0)
            )
            cfg.gait_static_idle = True
    env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)

    raw = env.unwrapped
    raw.set_spawn(-9, 0, 0)
    raw.set_command()
    obs, _ = env.reset()
    try:
        candidate = checkpoint
        print("CHECKPOINT", candidate, flush=True)
        raw.set_command()
        obs, _ = env.reset()
        agent = MotionPolicy(artifact, env, cfg, checkpoint, action, a.straight)
        with torch.inference_mode():
            for _ in range(4):
                agent.policy_mean_into(obs["policy"], action)
                obs, *_ = env.step(action)
        model = raw.model
        d = mujoco.MjData(model)
        feet = [model.geom(k + "_foot").id for k in LEGS]
        if a.turn_test:
            with torch.inference_mode():
                measure_turns(a, env, agent, action, d, feet, checkpoint)
            return
        print(
            "scale phase command falls [vx vy vz_std angular_speed height_std contact_speed joint_second_difference]"
        )
        with torch.inference_mode():
            for alpha in a.scales:
                for phase, (index, speed) in product(a.phases, enumerate(a.speeds)):
                    if not a.continuous or index == 0:
                        raw.set_command()
                        obs, _ = env.reset()
                        raw.phase.fill_(phase)
                        steering = Steering()
                        yaw = 0.0
                    scale = alpha or (
                        flat_clearance(speed, cfg.get("contact_cost", False))
                        if kind == "flat"
                        else 1.0
                    )
                    if raw.clearance_scale is not None:
                        raw.clearance_scale.fill_(scale)
                    rows = []
                    falls = truncations = 0
                    for j in range(120):
                        turn = steering.step(speed, 0, yaw)
                        raw.set_command(speed, turn)
                        raw._get_observations()
                        agent.policy_mean_into(obs["policy"], action, steering.mix)
                        obs, _, done, truncated, _ = env.step(action)
                        falls += int(done.item())
                        truncations += int(truncated.item())
                        d.qpos[:] = raw.qpos[0].cpu().numpy()
                        d.qvel[:] = raw.qvel[0].cpu().numpy()
                        mujoco.mj_forward(model, d)
                        yaw = math.atan2(d.xmat[1, 3], d.xmat[1, 0])
                        if a.snapshot_dir and j == 74:
                            np.savez(
                                a.snapshot_dir / f"{kind}_{speed}_{phase}.npz",
                                q=d.qpos,
                                v=d.qvel,
                                command=speed,
                            )
                        rows.append(
                            [
                                d.qvel[0],
                                d.qvel[1],
                                d.qvel[2],
                                np.linalg.norm(d.qvel[3:6]),
                                d.qpos[2],
                                contact_speed(model, d, feet),
                                *d.qpos[7:],
                            ]
                        )
                    all_frames = np.asarray(rows)
                    x = all_frames[45:]
                    contact = x[np.isfinite(x[:, 5]), 5]
                    metrics = dict(
                        vx=x[:, 0].mean(),
                        vy=x[:, 1].mean(),
                        vz_std=x[:, 2].std(),
                        angular_speed=x[:, 3].mean(),
                        height_std=x[:, 4].std(),
                        contact_speed=contact.mean() if contact.size else None,
                        joint_second_difference=np.abs(
                            np.diff(x[:, 6:], n=2, axis=0)
                        ).mean(),
                    )
                    print(
                        "METRIC",
                        scale,
                        phase,
                        speed,
                        falls,
                        np.round(list(metrics.values()), 4)
                        if contact.size
                        else metrics,
                        flush=True,
                    )
                    if a.jsonl:
                        record = dict(
                            checkpoint=checkpoint.name,
                            terrain=kind,
                            phase=phase,
                            segment=index,
                            command=speed,
                            scale=scale,
                            falls=falls,
                            truncations=truncations,
                            contact_frames=int(contact.size),
                            peak_angular_speed=all_frames[:, 3].max(),
                            planar_speed=np.linalg.norm(x[:, :2], axis=1).mean(),
                            **metrics,
                        )
                        with a.jsonl.open("a", encoding="utf-8") as out:
                            print(json.dumps(record, allow_nan=False), file=out)
    finally:
        env.close()


def measure_turns(a, env, agent, action, d, feet, checkpoint):
    raw = env.unwrapped
    model = raw.model
    for speed, rate in [(0.0, 0.8), (1.5, 0.5), (3.5, 0.4), (-1.5, 0.5)]:
        for phase in a.phases:
            raw.set_command()
            obs, _ = env.reset()
            raw.phase.fill_(phase)
            previous = 0.0
            steering = Steering()
            heading = 0.0
            for segment, (direction, count) in enumerate(
                [(0, 45), (1, 90), (-1, 90), (0, 45)]
            ):
                rows = []
                falls = 0
                for frame in range(count):
                    if a.legacy_turn:
                        if direction or not speed:
                            heading = previous
                            turn = direction * rate
                        else:
                            turn = max(
                                -0.65,
                                min(
                                    0.65,
                                    1.5 * math.remainder(heading - previous, math.tau),
                                ),
                            )
                    else:
                        turn = steering.step(speed, direction, previous)
                    if raw.clearance_scale is not None:
                        raw.clearance_scale.fill_(
                            flat_clearance(speed, raw.cfg.get("contact_cost", False))
                        )
                    raw.set_command(speed, turn)
                    raw._get_observations()
                    agent.policy_mean_into(obs["policy"], action, steering.mix)
                    obs, _, done, trunc, _ = env.step(action)
                    falls += int(done.item() or trunc.item())
                    d.qpos[:] = raw.qpos[0].cpu().numpy()
                    d.qvel[:] = raw.qvel[0].cpu().numpy()
                    mujoco.mj_forward(model, d)
                    yaw = math.atan2(d.xmat[1, 3], d.xmat[1, 0])
                    dy = math.remainder(yaw - previous, 2 * math.pi)
                    previous = yaw
                    vx, vy = d.qvel[:2]
                    rows.append(
                        [
                            dy * 30,
                            math.cos(yaw) * vx + math.sin(yaw) * vy,
                            -math.sin(yaw) * vx + math.cos(yaw) * vy,
                            contact_speed(model, d, feet),
                            np.linalg.norm(d.qvel[3:5]),
                            *d.qpos[7:],
                        ]
                    )
                x = np.array(rows)
                if rows:
                    rec = dict(
                        segment=segment,
                        checkpoint=checkpoint.name,
                        speed=speed,
                        phase=phase,
                        direction=direction,
                        falls=falls,
                        yaw=x[-30:, 0].mean(),
                        forward=x[-30:, 1].mean(),
                        side=np.abs(x[:, 2]).mean(),
                        slip=np.nanmean(x[:, 3]),
                        rock=x[:, 4].mean(),
                        jerk=np.abs(np.diff(x[:, 5:], n=2, axis=0)).mean(),
                        peak=np.abs(x[:, 0]).max(),
                    )
                    print("TURN", json.dumps(rec), flush=True)
                    if a.jsonl:
                        with a.jsonl.open("a") as out:
                            print(json.dumps(rec), file=out)


if __name__ == "__main__":
    main()
