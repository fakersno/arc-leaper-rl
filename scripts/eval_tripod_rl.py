"""Evaluate unassisted GPU TripodRLEnv policy with zero external root wrenches."""

from __future__ import annotations

import argparse

import gymnasium as gym
import torch
import warp as wp

import instantmimic.envs.leaper  # noqa: F401
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime
from omegaconf import open_dict


@torch.inference_mode()
def evaluate(checkpoint: str, steps: int = 180) -> None:
    runtime = load_artifact_playback_runtime(checkpoint, num_envs=4, use_cuda_graph=False)
    cfg = runtime.execution_config.env.copy()
    with open_dict(cfg):
        cfg.random_commands = False
    env = gym.make(runtime.semantic_config.task, cfg=cfg)
    raw = env.unwrapped
    agent = build_playback_agent_runtime(
        cfg=runtime.semantic_config,
        env=env,
        checkpoint_path=checkpoint,
        environment_cfg=cfg,
    ).agent
    cases = [
        ("stand", 0.0, 0.0),
        ("walk", 1.0, 0.0),
        ("turn_left", 0.9, 0.4),
        ("reverse", -0.65, 0.0),
    ]
    try:
        for name, fwd, yaw in cases:
            obs, _ = env.reset()
            falls = 0
            fwd_vels = []
            yaw_vels = []
            max_qfrc = 0.0
            for step in range(steps):
                raw.commands[:, 0] = fwd
                raw.commands[:, 1] = 0.0
                raw.commands[:, 2] = yaw
                action = agent.act(obs["policy"])[0]
                obs, _, terminated, _, _ = env.step(action)
                falls += int(terminated.sum().item())
                max_qfrc = max(
                    max_qfrc,
                    float(wp.to_torch(raw.mjw_data.qfrc_applied).abs().max().item()),
                )
                if step >= 45:
                    q = raw.qpos
                    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
                    fx = 1.0 - 2.0 * (y * y + z * z)
                    fy = 2.0 * (w * z + x * y)
                    v_fwd = fx * raw.qvel[:, 0] + fy * raw.qvel[:, 1]
                    fwd_vels.append(float(v_fwd.mean().item()))
                    yaw_vels.append(float(raw.qvel[:, 5].mean().item()))
            mean_fwd = sum(fwd_vels) / max(1, len(fwd_vels))
            mean_yaw = sum(yaw_vels) / max(1, len(yaw_vels))
            print(
                f"TRIPOD_RL case={name:9s} falls={falls} max_qfrc={max_qfrc:.4f} "
                f"fwd={mean_fwd:+.3f}/{fwd:+.2f} yaw={mean_yaw:+.3f}/{yaw:+.2f}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="data/leaper/policies/tripod_rl/checkpoints/agent_iter_5000.pt",
    )
    parser.add_argument("--steps", type=int, default=180)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.steps)
