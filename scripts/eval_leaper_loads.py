"""Measure solved foot loads at 120 Hz, plus velocity and shake at 30 Hz."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime
from scripts.eval_leaper_suite import _slip_speed, _yaw_rate_exact


@torch.inference_mode()
def evaluate(ck):
    rt = load_artifact_playback_runtime(ck, num_envs=1, use_cuda_graph=True)
    cfg = rt.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(Path("data/leaper/terrain/live_flat.xml").resolve())
        cfg.terrain_family = 0
        cfg.record_leap = True
        cfg.pounce_prob = cfg.push_prob = cfg.obs_noise_std = 0.0
        cfg.mass_range = cfg.friction_range = cfg.action_gain_range = 0.0
    env = gym.make(rt.semantic_config.task, cfg=cfg)
    raw = env.unwrapped
    result = {}
    try:
        agent = build_playback_agent_runtime(
            cfg=rt.semantic_config, env=env, checkpoint_path=ck, environment_cfg=cfg
        ).agent
        action = torch.zeros((1, 12), device=raw.device)
        raw.set_spawn(-9, 0, 0)
        for name, speed, yaw in [
            ("idle", 0, 0),
            ("walk", 2.2, 0),
            ("turn", 2.2, 0.6),
            ("run", 5.4, 0),
            ("reverse", -1.8, 0),
        ]:
            raw.set_command(speed, yaw)
            obs, _ = env.reset()
            raw.phase.zero_()
            loads, motion = [], []
            falls = 0
            for tick in range(150):
                raw.set_command(speed, yaw)
                raw._get_observations()
                agent.policy_mean_into(obs["policy"], action)
                obs, _, done, trunc, _ = env.step(action)
                falls += int((done | trunc).item())
                if tick < 30:
                    continue
                loads.append(raw.leap_samples[:, 37:41].clone())
                q, v = raw.qpos[0], raw.qvel[0]
                w, x, y, z = q[3:7]
                vx = (1 - 2 * (y * y + z * z)) * v[0] + 2 * (w * z + x * y) * v[1]
                motion.append(
                    torch.cat(
                        [
                            torch.stack(
                                [
                                    vx,
                                    _yaw_rate_exact(raw.qpos, raw.qvel)[0],
                                    _slip_speed(raw),
                                    v[3:5].norm(),
                                    q[2],
                                ]
                            ),
                            v[6:18],
                        ]
                    )
                )
            f = torch.cat(loads).cpu().clamp_min(0)
            m = torch.stack(motion).cpu()
            contact = f > 50
            t = torch.arange(1, len(f) + 1)[:, None]
            gap = (t - (t * contact).cummax(0).values).max(0).values / 120
            row = dict(
                falls=falls,
                duty=contact.float().mean(0).tolist(),
                max_air_s=gap.tolist(),
                load_share=(f.sum(0) / f.sum().clamp_min(1)).tolist(),
                vx=m[:, 0].mean().item(),
                yaw=m[:, 1].mean().item(),
                slip=m[:, 2].mean().item(),
                rock=m[:, 3].mean().item(),
                height_std_cm=m[:, 4].std().item() * 100,
                joint_accel=m[:, 5:].diff(dim=0).abs().mean().item() * 30,
            )
            result[name] = row
            print(
                ck.name,
                name,
                falls,
                *[round(a, 3) for a in row["duty"]],
                "|",
                *[
                    round(row[k], 3)
                    for k in (
                        "vx",
                        "yaw",
                        "slip",
                        "rock",
                        "height_std_cm",
                        "joint_accel",
                    )
                ],
                flush=True,
            )
        return result
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    configure_process()
    prepare_environment_runtime()
    args.out.mkdir(parents=True, exist_ok=True)
    for ck in args.checkpoints:
        (args.out / (ck.stem + ".json")).write_text(json.dumps(evaluate(ck), indent=2))
