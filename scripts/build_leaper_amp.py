"""Record and rank physically executed flat-ground clips for conditional AMP."""

import argparse
from pathlib import Path

import gymnasium as gym
import torch
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.amp import physical_features
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime
from scripts.eval_leaper_suite import _slip_speed, _yaw_rate_exact
from scripts.launch import FERAL, JOINT_NATIVE, JOINT_NATIVE_DR

# (forward, yaw), both turn directions and randomized phase per command
COMMANDS = [(-1.1, 0), (0, 0), (1.5, 0), (1.5, 0.38), (3.5, 0), (3.5, 0.3), (5.3, 0)]


@torch.inference_mode()
def record(
    checkpoint, commands, phase, frames=60, *, menu9=False, affine=None, head=None,
    batch_heads=None, terrain=None, feedback=None, spawns=None, measure_load=False,
    support=None, measure_pose=False,
):
    n = len(commands)
    runtime = load_artifact_playback_runtime(
        checkpoint, num_envs=n, use_cuda_graph=True
    )
    cfg = runtime.execution_config.env.copy()
    with open_dict(cfg):
        from instantmimic.envs.leaper.extreme_terrain import KINDS
        kind = terrain or "flat"
        cfg.sim.mjcf_path = str(Path(f"data/leaper/terrain/live_{kind}.xml").resolve())
        cfg.terrain_family = KINDS.index(kind)
        if head is not None:
            cfg.charge_head = head
        cfg.episode_length_s = 120.0
        cfg.pounce_prob = 0.0
        if menu9 and kind == "flat":
            cfg.predator_stride = 1.65
            cfg.scale_swing = True
        elif not menu9:
            cfg.push_prob = cfg.obs_noise_std = 0.0
            cfg.mass_range = cfg.friction_range = cfg.action_gain_range = 0.0
    env = gym.make(runtime.semantic_config.task, cfg=cfg)
    try:
        raw = env.unwrapped
        agent = build_playback_agent_runtime(
            cfg=runtime.semantic_config,
            env=env,
            checkpoint_path=checkpoint,
            environment_cfg=cfg,
        ).agent
        if terrain is not None:
            raw.set_spawn(-9, 0, 0)
            if spawns is not None:
                raw.spawn[:, 1:].copy_(spawns)
            raw.set_command()
        obs, _ = env.reset()
        if batch_heads is not None:
            if batch_heads.shape not in ((n, 8, 48), (n, 9, 48)):
                raise ValueError("Expected one direct output layer per environment")
            raw.charge_head = batch_heads.to(raw.device).transpose(0, 1)
        if feedback is not None:
            raw.rest_feedback = feedback.to(raw.device)
        if support is not None:
            raw.support_feedback = support.to(raw.device).unsqueeze(0).expand(8, -1, -1)
        raw.phase.copy_(phase.to(raw.device))
        commands = commands.to(raw.device)
        if commands.ndim == 3 and commands.shape[1] != frames + 30:
            raise ValueError("Command sequences must include 30 warmup frames")
        action = torch.zeros((n, 12), device=raw.device)
        if affine is not None:
            coeff = affine.to(raw.device)
            gain, offset = coeff[:, :24].chunk(2, dim=1)
        clips, stats = [], []
        if measure_load:
            import mujoco_warp as mjw
            import warp as wp
            data = raw.mjw_data
            slots = torch.arange(data.contact.geom.shape[0], device=raw.device, dtype=torch.int32)
            indices = wp.from_torch(slots)
            forces = wp.zeros(slots.numel(), dtype=wp.spatial_vector, device=data.qpos.device)
            feet = wp.to_torch(raw._foot_ids)
        failed = torch.zeros(n, dtype=torch.bool, device=raw.device)
        for step in range(30 + frames):
            speed, yaw = (commands[:, step] if commands.ndim == 3 else commands).T
            raw.set_command(speed, yaw)
            raw._get_observations()
            agent.policy_mean_into(obs["policy"], action)
            if affine is not None:
                action.mul_(1 + gain).add_(offset)
                if coeff.shape[1] == 48:
                    action.add_(obs["policy"][:,49:50]*coeff[:,24:36]+obs["policy"][:,50:51]*coeff[:,36:48])
            obs, _, done, trunc, _ = env.step(action)
            failed |= done | trunc
            if step < 30:
                continue
            q, v = raw.qpos, raw.qvel
            w, x, y, z = q[:, 3:7].T
            vx = (1 - 2 * (y * y + z * z)) * v[:, 0] + 2 * (w * z + x * y) * v[:, 1]
            clips.append(physical_features(raw))
            if measure_pose:
                up = 1 - 2 * (x.square() + y.square())
                tilt = up.clamp(-1, 1).acos().rad2deg()
                clips[-1] = torch.cat([clips[-1], tilt[:, None]], 1)
            if measure_load:
                # Vertical height thresholds misclassify spherical feet on side slopes.
                mjw.contact_force(raw.mjw_model, data, indices, False, forces)
                pairs = wp.to_torch(data.contact.geom)
                active = (slots < wp.to_torch(data.nacon)[0]) & (wp.to_torch(forces)[:, 0] > 1.0)
                hit = (pairs[:, :, None] == feet).any(1) & active[:, None]
                loaded = torch.zeros(n, 4, device=raw.device)
                worlds = wp.to_torch(data.contact.worldid).long().clamp(0, n-1)
                loaded.index_add_(0, worlds, hit.float())
                clips[-1][:, 32:36] = (loaded == 0).float()
            stats.append(
                torch.stack(
                    [
                        _slip_speed(raw, per_env=True),
                        vx - speed,
                        _yaw_rate_exact(q, v) - yaw,
                        v[:, 3:5].norm(dim=1),
                        v[:, 2],
                        q[:, 2],
                    ],
                    dim=1,
                )
            )
        return torch.stack(clips, 1).cpu(), torch.stack(stats, 1).cpu(), failed.cpu()
    finally:
        env.close()


def build(path, grounded=False):
    rng = torch.Generator().manual_seed(714)
    cmd = torch.tensor(COMMANDS).repeat(64, 1)
    cmd[:, 0] *= 0.88 + 0.24 * torch.rand(len(cmd), generator=rng)
    cmd[:, 1] *= torch.randint(2, (len(cmd),), generator=rng) * 2 - 1
    phase = torch.rand(len(cmd), generator=rng)
    recordings = [
        record(ck, cmd, phase) for ck in (JOINT_NATIVE_DR, JOINT_NATIVE, FERAL)
    ]
    clips, stats, failed = [torch.cat(xs) for xs in zip(*recordings, strict=True)]
    slip, vx, yaw, wobble, vz, height = stats.unbind(2)
    # Whole clips preserve stance/swing transitions. Reject tracking shortcuts.
    cost = (
        2 * slip.mean(1)
        + vx.mean(1).abs()
        + 2 * yaw.mean(1).abs()
        + wobble.mean(1)
        + 0.25 * vz.diff(dim=1).abs().mean(1)
    )
    if grounded:
        air = clips[:, :, 32:36]
        duty = 1 - air.mean(1)
        print(
            "v3 per-foot near-ground fractions",
            duty[: len(cmd)].reshape(64, 7, 4).mean(0),
        )
        # Prefer repeated support across all four legs, never long hovering.
        floating = air.unfold(1, 15, 1).amin(-1).mean((1, 2))
        accel = clips[:, :, 12:24].diff(dim=1).abs().mean((1, 2))
        cost += (
            2.5 * (1 - duty.min(1).values)
            + 3 * floating
            + 2 * accel
            + wobble.mean(1)
            + 2 * height.std(1)
        )
    valid = ~failed & torch.isfinite(clips).all((1, 2)) & torch.isfinite(cost)
    bank = []
    for group in range(len(COMMANDS)):
        ids = torch.where(valid & (clips[:, :, -1] == group).all(1))[0]
        if len(ids) < 32:
            raise ValueError(f"Only {len(ids)} usable clips in group {group}")
        keep = ids[cost[ids].argsort()[:32]]
        print(
            group,
            "sources",
            (keep // len(cmd)).bincount(minlength=3).tolist(),
            "cost",
            float(cost[ids].mean()),
            "->",
            float(cost[keep].mean()),
        )
        selected = clips[keep]
        bank.append(torch.cat([selected[:, :-1], selected[:, 1:]], 2).flatten(0, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.stack(bank), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("logs/leaper_amp/physical.pt"))
    parser.add_argument("--grounded", action="store_true")
    args = parser.parse_args()
    configure_process()
    prepare_environment_runtime()
    build(args.out, args.grounded)
