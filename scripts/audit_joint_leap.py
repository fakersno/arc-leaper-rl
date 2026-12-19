"""Headless paired ARC Leap comparison in the real MuJoCo Warp runtime."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.leap_skill import (
    AppliedForceAudit,
    FlightServos,
    FootLoads,
    JointOnlyLeap,
    LeapPhase,
    LeapSkill,
)
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime


def evaluate(env, agent, speed, warmup, mode):
    raw = env.unwrapped
    skill = JointOnlyLeap() if mode == "joint_only" else LeapSkill()
    audit = AppliedForceAudit(raw)
    motors = FlightServos.from_warp(raw)
    loads = FootLoads(raw)
    support = wp.to_torch(raw.mjw_data.qfrc_constraint)
    action = torch.zeros((1, 12), device=raw.device)
    raw.allow_high_jump = False
    raw.set_spawn(-9.0, 0.0, 0.0)
    raw.set_command(speed, 0.0)
    obs, _ = env.reset()

    def step(command, bias, blend):
        raw.set_command(command, 0.0)
        raw._get_observations()
        agent.policy_mean_into(obs["policy"], action)
        motors.apply_policy(skill, bias, blend, action, float(raw.cfg.action_scale))
        return env.step(action)

    takeoff = touchdown = None
    peak = -float("inf")
    failed = False
    root_peak = 0.0
    post_contact = 0
    stable_ticks = 0
    min_up = 1.0
    previous_vz = 0.0
    unsupported_ticks = 0
    # Observe through 1.5 s after first verified contact, not merely COOL DOWN.
    try:
        for _ in range(warmup):
            if mode != "assisted":
                audit.check()
            obs, _, terminated, truncated, _ = step(speed, np.zeros(12), 0.0)
            if mode != "assisted":
                audit.check()
            if terminated.item() or truncated.item():
                return dict(mode=mode, speed=speed, warmup=warmup, warmup_failed=True)
        skill.trigger()
        for _ in range(200):
            raw.allow_high_jump = skill.allow_high_jump
            q = raw.qpos[0].cpu().numpy()
            v = raw.qvel[0].cpu().numpy()
            foot_loads = loads.read()
            upward_contact = max(float(support[0, 2]), float(foot_loads.sum()))
            if takeoff is None and skill.phase == LeapPhase.AIRBORNE and upward_contact <= 80:
                takeoff = q[:3].copy()
            if takeoff is not None and touchdown is None:
                unsupported_ticks += upward_contact <= 80
                peak = max(peak, float(q[2]))
                if upward_contact > 80 and previous_vz < 0 and skill.phase == LeapPhase.AIRBORNE:
                    touchdown = q[:3].copy()
            previous_vz = float(v[2])
            wrench, bias, blend = skill.step(
                q, v, ground_z=float(raw.terrain_state[0, 0]),
                support_force=float(support[0, 2]), foot_loads=foot_loads,
            )
            if mode == "zeroed_original":
                wrench.fill(0)
            if mode == "assisted":
                audit.generalized[0, :6] = action.new_tensor(wrench)
                root_peak = max(root_peak, float(audit.generalized[0, :6].abs().max()))
            else:
                # Don't clear the buffers in this audit: an unexpected force must fail.
                if np.any(wrench):
                    raise RuntimeError("Joint-only controller requested a body force")
                audit.check()
            obs, _, terminated, truncated, _ = step(speed * skill.command_gain, bias, blend)
            if mode != "assisted":
                audit.check()
            if touchdown is not None:
                post_contact += 1
                qw, qx, qy, qz = raw.qpos[0, 3:7].cpu().numpy()
                up = float(1 - 2 * (qx * qx + qy * qy))
                min_up = min(min_up, up)
                stable_ticks = stable_ticks + 1 if up > 0.90 else 0
            if terminated.item() or truncated.item():
                failed = True
                break
            if post_contact == 45:
                break
        return dict(
            mode=mode,
            speed=speed,
            warmup=warmup,
            rise_m=round(peak - float(takeoff[2]), 3) if takeoff is not None else None,
            distance_m=(
                round(float(touchdown[0] - takeoff[0]), 3) if touchdown is not None else None
            ),
            terminated=failed,
            stable_landing=(
                post_contact == 45 and stable_ticks >= 15 and not failed
                and unsupported_ticks >= 2 and peak - float(takeoff[2]) >= 0.05
            ),
            airborne_ticks=unsupported_ticks,
            post_contact_ticks=post_contact,
            min_landing_up=round(min_up, 4) if touchdown is not None else None,
            force_audit_samples=audit.samples,
            peak_abs_root_input=round(root_peak, 3),
        )
    finally:
        motors.restore()


def run(checkpoint=None):
    """Print independently measured outcomes; a fall remains an outcome, not an error."""
    configure_process()
    prepare_environment_runtime()
    checkpoint = checkpoint or Path("data/leaper/policies/arc_beast/checkpoints/agent_iter_150.pt")
    runtime = load_artifact_playback_runtime(checkpoint, num_envs=1, use_cuda_graph=True)
    cfg = runtime.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(Path("data/leaper/terrain/live_flat.xml").resolve())
        cfg.terrain_family = 0
        cfg.episode_length_s = 60.0
        cfg.pounce_prob = 0.0
        cfg.record_leap = True
    development = ((1.5, 10), (1.5, 20), (3.5, 20), (1.5, 25), (3.5, 30))
    additional = ((1.5, 35), (2.2, 37), (3.5, 40))
    for speed, warmup in (*development, *additional):
        modes = ("assisted", "zeroed_original", "joint_only") if (
            speed, warmup
        ) in development else ("joint_only",)
        for mode in modes:
            env = gym.make(runtime.semantic_config.task, cfg=cfg.copy(), render_mode=None)
            try:
                agent = build_playback_agent_runtime(
                    cfg=runtime.semantic_config, env=env, checkpoint_path=checkpoint, environment_cfg=cfg
                ).agent
                print("LEAP_AUDIT " + json.dumps(evaluate(env, agent, speed, warmup, mode)), flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    run()
