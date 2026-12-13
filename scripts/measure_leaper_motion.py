"""Compare the live policy on flat ground at 30 Hz, excluding 1.5 s startup."""

import argparse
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
from instantmimic.play.setup import build_playback_agent_runtime
from play_leaper_live import flat_clearance


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[0.0],
        help="0 selects live flat tuning",
    )
    p.add_argument("--yaw-gain", type=float, default=6.0)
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
    a = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    pointer = Path("workspaces/leaper/extreme/checkpoint.txt")
    preset = Path("data/leaper/policies/moderate/checkpoints/default.pt")
    checkpoint = a.checkpoint or (preset if preset.is_file() else None)
    if checkpoint is None and pointer.exists():
        candidate = Path(pointer.read_text().strip())
        if candidate.is_file():
            checkpoint = candidate
    checkpoint = checkpoint or Path(
        "data/leaper/policies/extreme_v4/checkpoints/agent_iter_3000.pt"
    )
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, use_cuda_graph=True
    )
    if a.speeds is None:
        easy = any(
            k in artifact.semantic_config.task
            for k in ("FeedbackEasy", "FeedbackModerate")
        )
        a.speeds = [1.5, 3.5, -1.5] if easy else [3, 9, -3]
    action = torch.zeros((1, 12), device="cuda")

    kind = a.kind
    i = KINDS.index(kind)
    cfg = artifact.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(Path(f"data/leaper/terrain/live_{kind}.xml").resolve())
        cfg.terrain_family = i
        cfg.scale_swing = kind == "flat" or any(a.scales)
        cfg.episode_length_s = 600.0
        if "Feedback" in artifact.semantic_config.task:
            cfg.gait_yaw_gain = a.yaw_gain
            cfg.gait_static_idle = True
    env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)

    raw = env.unwrapped
    raw.set_spawn(-9, 0, 0)
    raw.set_command()
    obs, _ = env.reset()
    for candidate in [checkpoint, *a.compare]:
        print("CHECKPOINT", candidate, flush=True)
        raw.set_command()
        obs, _ = env.reset()
        agent = build_playback_agent_runtime(
            cfg=artifact.semantic_config,
            env=env,
            checkpoint_path=candidate,
            environment_cfg=cfg,
        ).agent
        with torch.inference_mode():
            for _ in range(4):
                agent.policy_mean_into(obs["policy"], action)
                obs, *_ = env.step(action)
        model = raw.model
        d = mujoco.MjData(model)
        feet = [model.geom(k + "_foot").id for k in LEGS]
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
                        turn = 0.0
                    scale = alpha or (flat_clearance(speed) if kind == "flat" else 1.0)
                    if raw.clearance_scale is not None:
                        raw.clearance_scale.fill_(scale)
                    rows = []
                    falls = 0
                    for j in range(120):
                        raw.set_command(speed, turn)
                        raw._get_observations()
                        agent.policy_mean_into(obs["policy"], action)
                        obs, _, done, _, _ = env.step(action)
                        falls += int(done.item())
                        d.qpos[:] = raw.qpos[0].cpu().numpy()
                        d.qvel[:] = raw.qvel[0].cpu().numpy()
                        mujoco.mj_forward(model, d)
                        turn = float(
                            np.clip(
                                -1.5 * math.atan2(d.xmat[1, 3], d.xmat[1, 0]),
                                -0.65,
                                0.65,
                            )
                        )
                        if speed == 0:
                            turn = 0.0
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
                                point = vel[3:] + np.cross(
                                    vel[:3], c.pos - d.geom_xpos[foot]
                                )
                                slip.append(np.linalg.norm(point[:2]))
                        rows.append(
                            [
                                d.qvel[0],
                                d.qvel[1],
                                d.qvel[2],
                                np.linalg.norm(d.qvel[3:6]),
                                d.qpos[2],
                                np.mean(slip) if slip else np.nan,
                                *d.qpos[7:],
                            ]
                        )
                    x = np.array(rows)[45:]
                    print(
                        "METRIC",
                        scale,
                        phase,
                        speed,
                        falls,
                        np.round(
                            [
                                *x[:, :2].mean(0),
                                x[:, 2].std(),
                                x[:, 3].mean(),
                                x[:, 4].std(),
                                np.nanmean(x[:, 5]),
                                np.mean(np.abs(np.diff(x[:, 6:], n=2, axis=0))),
                            ],
                            4,
                        ),
                        flush=True,
                    )
    env.close()


if __name__ == "__main__":
    main()
