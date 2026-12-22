"""Flat-ground diagnostic suite for Leaper checkpoints.

For every checkpoint and gait segment (stand / walk / walk-turn / trot /
trot-turn / reverse) it reports falls, forward velocity tracking, yaw rate
tracking, contact-foot slip speed and minimum uprightness.  The slip metric
matches the training support cost: foot contact point velocity ``v + w x r``
averaged over feet within 0.165 m of the flat ground.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.terrain_kernels import sample as _sample_height
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime


@wp.kernel(enable_backward=False)
def _ground_height_kernel(
    xs: wp.array(dtype=float),
    ys: wp.array(dtype=float),
    heights: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    out: wp.array(dtype=float),
):
    i = wp.tid()
    out[i] = _sample_height(heights, xs[i], ys[i], hx, hy, spacing)

FPS = 30.0
SEGMENTS = [
    ("stand", 2.0, 0.0, 0.0),
    ("walk", 3.0, 1.5, 0.0),
    ("walk_turn", 2.0, 1.5, 0.42),
    ("trot", 3.0, 3.5, 0.0),
    ("trot_turn", 1.5, 3.5, -0.30),
    ("reverse", 2.0, -1.2, 0.0),
]


def _yaw_rate_exact(qpos: torch.Tensor, qvel: torch.Tensor) -> torch.Tensor:
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    # R columns: body yaw axis z_world = R[:, 2]
    r02 = 2.0 * (x * z + w * y)
    r12 = 2.0 * (y * z - w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return qvel[:, 3] * r02 + qvel[:, 4] * r12 + qvel[:, 5] * r22


def _slip_speed(raw, *, per_env=False) -> torch.Tensor:
    cvel = wp.to_torch(raw.mjw_data.cvel)
    geoms = wp.to_torch(raw.mjw_data.geom_xpos)
    com = wp.to_torch(raw.mjw_data.subtree_com)[:, 1]
    foot_ids = wp.to_torch(raw._foot_ids).long()
    body_ids = wp.to_torch(raw.mjw_model.geom_bodyid).long()[foot_ids]
    p = geoms[:, foot_ids]  # (n, 4, 3)
    xs = p[..., 0].reshape(-1).contiguous()
    ys = p[..., 1].reshape(-1).contiguous()
    ground = torch.zeros_like(xs)
    wp.launch(
        _ground_height_kernel,
        xs.numel(),
        inputs=[
            wp.from_torch(xs),
            wp.from_torch(ys),
            raw._heights,
            float(raw.half_x),
            float(raw.half_y),
            float(raw.spacing),
            wp.from_torch(ground),
        ],
    )
    ground = ground.reshape(p[..., 0].shape)
    arm = p - torch.tensor([0.0, 0.0, 0.16], device=p.device) - com[:, None, :]
    twist = cvel[:, body_ids]  # (n, 4, 6) = [angular(3), linear(3)]
    ang = twist[..., :3]
    lin = twist[..., 3:]
    vel = lin + torch.cross(ang, arm, dim=-1)
    mask = (p[..., 2] - ground) < 0.165
    speed = vel[..., :2].norm(dim=-1) * mask
    count = mask.sum(dim=-1).clamp_min(1)
    slip = speed.sum(dim=-1) / count
    return slip if per_env else slip.mean()


@torch.inference_mode()
def evaluate(checkpoint: Path, seconds_scale: float = 1.0) -> dict:
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, use_cuda_graph=False
    )
    cfg = artifact.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(Path("data/leaper/terrain/live_flat.xml").resolve())
        cfg.terrain_family = 0
        cfg.episode_length_s = 120.0
        cfg.pounce_prob = 0.0
    env = gym.make(artifact.semantic_config.task, cfg=cfg)
    raw = env.unwrapped
    agent = build_playback_agent_runtime(
        cfg=artifact.semantic_config,
        env=env,
        checkpoint_path=checkpoint,
        environment_cfg=cfg,
    ).agent
    action = torch.zeros((1, 12), device=raw.device)
    results = {}
    try:
        for name, duration, forward, yaw in SEGMENTS:
            obs, _ = env.reset()
            steps = max(1, int(round(duration * seconds_scale * FPS)))
            warmup = min(15, steps // 4)
            vxs, yaws, slips, ups = [], [], [], []
            falls = 0
            for step in range(steps):
                raw.set_command(forward, yaw, 0.0)
                raw._get_observations()
                agent.policy_mean_into(obs["policy"], action)
                obs, _, terminated, truncated, _ = env.step(action)
                falls += int(terminated.sum().item())
                q = raw.qpos[0]
                v = raw.qvel[0]
                w, x, y, z = q[3], q[4], q[5], q[6]
                cy = 1.0 - 2.0 * (y * y + z * z)
                sy = 2.0 * (w * z + x * y)
                vx = cy * v[0] + sy * v[1]
                up = 2.0 * (w * w + z * z) - 1.0
                if step >= warmup:
                    vxs.append(float(vx))
                    yaws.append(float(_yaw_rate_exact(q[None], v[None])[0]))
                    slips.append(float(_slip_speed(raw)))
                    ups.append(float(up))
            results[name] = {
                "falls": falls,
                "vx": round(sum(vxs) / max(1, len(vxs)), 3),
                "vx_target": forward,
                "yaw": round(sum(yaws) / max(1, len(yaws)), 3),
                "yaw_target": yaw,
                "slip": round(sum(slips) / max(1, len(slips)), 3),
                "min_up": round(min(ups), 3) if ups else None,
            }
    finally:
        env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    configure_process()
    prepare_environment_runtime()
    report = {}
    for ck in args.checkpoints:
        metrics = evaluate(ck, args.scale)
        report[ck.as_posix()] = metrics
        print(f"== {ck.as_posix()}")
        for name, m in metrics.items():
            print(
                f"  {name:10s} falls={m['falls']} vx={m['vx']:+.3f}/{m['vx_target']:+.2f} "
                f"yaw={m['yaw']:+.3f}/{m['yaw_target']:+.2f} slip={m['slip']:.3f} "
                f"min_up={m['min_up']}"
            )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
