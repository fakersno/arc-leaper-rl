"""Bounded baseline of the incumbent single-world GPU viewer, at native quality."""

import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from omegaconf import open_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime
from play_leaper import render_frame, renderer_setup


def main():
    configure_process()
    prepare_environment_runtime()
    checkpoint = Path("workspaces/leaper/terrain/checkpoint.txt").read_text().strip()
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, use_cuda_graph=True
    )
    cfg = artifact.execution_config.env
    model = Path("data/leaper/terrain/view_stairs_317.xml").resolve()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(model)
        cfg.terrain_family = 2
        cfg.episode_length_s = 600.0
    env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)
    raw = env.unwrapped
    agent = build_playback_agent_runtime(
        cfg=artifact.semantic_config,
        env=env,
        checkpoint_path=Path(checkpoint),
        environment_cfg=cfg,
    ).agent
    raw.set_spawn(-9, 0, 0)
    raw.set_command(1.2, 0)
    obs, _ = env.reset()
    action = torch.zeros((1, 12), device=raw.device)
    bundle = renderer_setup(model)
    times = []
    with torch.inference_mode():
        for i in range(340):
            if i % 120 == 0:
                obs, _ = env.reset()
            t = time.perf_counter()
            raw.set_command(1.2, 0)
            raw._get_observations()
            agent.policy_mean_into(obs["policy"], action)
            obs, *_ = env.step(action)
            q = raw.qpos[0].cpu().numpy()
            t1 = time.perf_counter()
            render_frame(bundle, q, "profile", i / 30)
            t2 = time.perf_counter()
            if i >= 40:
                times.append([(t1 - t) * 1000, (t2 - t1) * 1000, (t2 - t) * 1000])
    a = np.array(times)
    result = dict(
        samples=len(a),
        resolution=[960, 720],
        shadow_size=4096,
        policy_hz=30,
        physics_hz=120,
        backend="incumbent GPU world + CPU readback + CPU full-forward render sync",
        work_mean_ms=dict(
            zip(
                ["policy_physics_readback", "render", "total"],
                a.mean(axis=0).tolist(),
                strict=True,
            )
        ),
        work_p95_ms=dict(
            zip(
                ["policy_physics_readback", "render", "total"],
                np.percentile(a, 95, axis=0).tolist(),
                strict=True,
            )
        ),
        forced_frame_ms=1000 / 30,
        raw_samples_ms=a.tolist(),
        interference="no other owned GPU jobs",
    )
    out = Path("workspaces/leaper/extreme/optimization")
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "raw_samples_ms"}))
    env.close()
    bundle[-1].close()


if __name__ == "__main__":
    main()
