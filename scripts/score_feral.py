"""Rank Feral policies by upright completion and progress on unseen terrain patches."""

import argparse
from pathlib import Path

import gymnasium as gym
import torch
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS, PATCH, emit, make_atlas
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime


@torch.inference_mode()
def evaluate(ck, atlas, validation):
    # Both directions, two speeds and three lateral offsets per map and level.
    lanes = [
        (i, j, s, y, d)
        for i in range(1, len(KINDS))
        for j in range(3)
        for s in (2.2, 5.4)
        for y in (-6.0, 0.0, 6.0)
        for d in (-1.0, 1.0)
    ]
    n = len(lanes)
    runtime = load_artifact_playback_runtime(ck, num_envs=n, use_cuda_graph=True)
    cfg = runtime.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(atlas.resolve())
        cfg.episode_length_s = 30.0
        cfg.pounce_prob = 0.0
        cfg.scale_swing = False
    env = gym.make(runtime.semantic_config.task, cfg=cfg)
    try:
        r = env.unwrapped
        device = r.device
        kind, level, speed, offset, direction = torch.tensor(lanes, device=device).T
        start = (kind - 4) * PATCH - direction * 14
        lateral = (level - 1) * PATCH + offset
        r.spawn[:, 0] = 1
        r.spawn[:, 1] = start
        r.spawn[:, 2] = lateral
        r.spawn[:, 3] = (direction < 0).float() * torch.pi
        r.set_command()
        obs, _ = env.reset()
        agent = build_playback_agent_runtime(
            cfg=runtime.semantic_config,
            env=env,
            checkpoint_path=ck,
            environment_cfg=cfg,
        ).agent
        action = torch.zeros((n, 12), device=device)
        for _ in range(4):
            agent.policy_mean_into(obs["policy"], action)
            obs, *_ = env.step(action)
        obs, _ = env.reset()
        r.phase.copy_(torch.arange(n, device=device) % 4 / 4.0)
        rate = torch.zeros_like(speed)
        alive = torch.ones_like(speed, dtype=torch.bool)
        for step in range(180):
            w, x, y, z = r.qpos[:, 3:7].T
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            error = torch.atan2(-direction * yaw.sin(), direction * yaw.cos())
            target = (1.5 * error).clamp(-0.32, 0.32)
            rate += ((target - rate) * 0.52).clamp(-0.14, 0.14)
            rate = torch.where((target - rate).abs() < 0.006, target, rate)
            r.manual_commands[:, 1] = r.commands[:, 0] = speed
            r.manual_commands[:, 3] = r.commands[:, 2] = rate
            r._get_observations()
            agent.policy_mean_into(obs["policy"], action)
            obs, _, done, trunc, _ = env.step(action)
            up = 2 * (r.qpos[:, 3].square() + r.qpos[:, 6].square()) - 1
            alive &= ~(done | trunc) & (up > 0)
        dx = direction * (r.qpos[:, 0] - start)
        dy = (r.qpos[:, 1] - lateral).abs()
        progress = ((dx - 0.5 * dy) / (speed * 6)).clamp(0, 1)
        passed = alive & (up > 0.8) & (dx > speed * 4.2) & (dy < 5)
        score = torch.where(alive, 0.5 * passed.float() + 0.5 * progress, 0.0)
        values = [
            score.mean(),
            passed.float().mean(),
            alive.float().mean(),
            *(score[kind == i].mean() for i in range(1, 9)),
        ]
        return [round(float(x), 5) for x in values]
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=114619)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    atlas = Path(f"data/leaper/terrain/validation_{args.seed}.xml")
    emit(make_atlas(args.seed, (0.7, 0.9, 1.0)), atlas)
    for ck in args.weights:
        print("SCORE", ck.as_posix(), *evaluate(ck, atlas, args.seed), flush=True)


if __name__ == "__main__":
    main()
