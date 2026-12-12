"""Evaluate terrain traversal by physical progress, not merely staying upright."""

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS, emit, make_course
from instantmimic.envs.leaper.terrain import FAMILIES, course, write_model
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--kinds", nargs="+", choices=KINDS)
    p.add_argument("--extreme", action="store_true")
    p.add_argument(
        "--large-course",
        action="store_true",
        help="Validate the same 256x128m maps used by the live viewer",
    )
    p.add_argument("--distance", type=float)
    p.add_argument("--seeds", nargs="+", type=int, default=[317, 911])
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--speed", type=float, default=1.2)
    p.add_argument(
        "--static-idle",
        action="store_true",
        help="Use a static reference after command smoothing reaches zero",
    )
    p.add_argument(
        "--yaw-gain", type=float, help="Diagnostic gait yaw feedforward override"
    )
    p.add_argument(
        "--action-scale", type=float, help="Diagnostic residual scaling override"
    )
    p.add_argument(
        "--zero-actions",
        action="store_true",
        help="Diagnostic reference-controller ablation",
    )
    p.add_argument(
        "--nominal",
        action="store_true",
        help="Verify exact authored slope and tread limits without seed-dependent stretching",
    )
    p.add_argument(
        "--open-loop",
        action="store_true",
        help="Disable waypoint steering for controller diagnostics",
    )
    p.add_argument(
        "--output", type=Path, default=Path("workspaces/leaper/terrain/evaluation")
    )
    args = p.parse_args()
    families = KINDS if args.extreme else FAMILIES
    args.kinds = args.kinds or list(families)
    distance = args.distance or (36.0 if args.extreme else 18.0)
    spawn_x = -distance / 2
    configure_process()
    prepare_environment_runtime()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed in args.seeds:
        for family, kind in enumerate(families):
            if kind not in args.kinds:
                continue
            field = (
                make_course(kind, seed, args.difficulty, large=args.large_course)
                if args.extreme
                else course(kind, seed, args.difficulty, variation=not args.nominal)
            )
            model_path = (emit if args.extreme else write_model)(
                field,
                Path(
                    f"data/leaper/terrain/{'extreme' if args.extreme else 'test'}_{kind}_{seed}_{args.difficulty:g}_{'nominal' if args.nominal else 'heldout'}_v{args.speed:g}{'_large' if args.large_course else ''}.xml"
                ),
            )
            artifact = load_artifact_playback_runtime(
                args.checkpoint, num_envs=1, seed=seed, use_cuda_graph=True
            )
            cfg = artifact.execution_config.env
            with open_dict(cfg):
                cfg.sim.mjcf_path = str(model_path.resolve())
                cfg.terrain_family = family
                cfg.episode_length_s = 600.0
                if args.action_scale is not None:
                    cfg.action_scale = args.action_scale
                if args.yaw_gain is not None:
                    cfg.gait_yaw_gain = args.yaw_gain
                cfg.gait_static_idle = args.static_idle
            env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)
            raw = env.unwrapped
            agent = build_playback_agent_runtime(
                cfg=artifact.semantic_config,
                env=env,
                checkpoint_path=args.checkpoint,
                environment_cfg=cfg,
            ).agent
            action = torch.zeros((1, 12), device=raw.device)
            raw.set_spawn(spawn_x, 0, 0)
            raw.set_command()
            obs, _ = env.reset()
            for _ in range(3):
                obs, *_ = env.step(action)
            raw.common_step_counter.zero_()
            obs, _ = env.reset(seed=seed)
            traces = []
            poses = []
            observations = []
            actions = []
            commands = []
            falls = 0
            timeouts = 0
            overflow = 0
            walk_seconds = distance / args.speed
            segments = [
                ("STAND", 0.0, 1.5),
                ("TRAVERSE", args.speed, walk_seconds),
                ("STOP", 0.0, 2.0),
            ]
            with torch.inference_mode():
                frame = 0
                for segment, (label, speed, seconds) in enumerate(segments):
                    for _ in range(round(seconds / raw.step_dt)):
                        turn = 0.0
                        if speed > 0 and not args.open_loop:
                            current = raw.qpos[0].cpu().numpy()
                            qw, qx, qy, qz = current[3:7]
                            yaw = math.atan2(
                                2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)
                            )
                            desired = math.atan2(
                                -float(current[1]),
                                max(4.0, distance / 2 + 3 - float(current[0])),
                            )
                            error = math.atan2(
                                math.sin(desired - yaw), math.cos(desired - yaw)
                            )
                            turn = float(np.clip(1.5 * error, -0.6, 0.6))
                        raw.set_command(speed, turn)
                        raw._get_observations()
                        observations.append(obs["policy"][0].cpu().numpy().copy())
                        if args.zero_actions:
                            action.zero_()
                        else:
                            agent.policy_mean_into(obs["policy"], action)
                        actions.append(action[0].cpu().numpy().copy())
                        obs, reward, done, truncated, _ = env.step(action)
                        wp.synchronize()
                        q = raw.qpos[0].cpu().numpy().copy()
                        v = raw.qvel[0].cpu().numpy().copy()
                        state = raw.terrain_state[0].cpu().numpy()
                        up = 1 - 2 * (q[4] ** 2 + q[5] ** 2)
                        fell = int(done.item())
                        falls += fell
                        timeouts += int(truncated.item())
                        overflow |= int(wp.to_torch(raw.mjw_data.overflow)[0].item())
                        traces.append(
                            [
                                frame * raw.step_dt,
                                segment,
                                speed,
                                q[0],
                                q[1],
                                q[2],
                                v[0],
                                v[1],
                                v[5],
                                q[2] - state[0],
                                up,
                                fell,
                                float(reward.item()),
                            ]
                        )
                        poses.append(q)
                        commands.append([speed, turn])
                        frame += 1
            rows = np.array(traces)
            moving = rows[:, 1] == 1
            progress = float(rows[moving, 3][-1] - spawn_x)
            error = float(np.abs(rows[moving, 6] - args.speed).mean())
            stop = float(np.linalg.norm(rows[-30:, 6:8], axis=1).mean())
            stop_yaw = float(np.abs(rows[-30:, 8]).mean())
            lateral = float(np.max(abs(rows[:, 4])))
            steady = float(rows[moving, 6][-min(60, int(moving.sum())) :].mean())
            collision_overflow = overflow & ~((1 << 9) | (1 << 10))
            passed = (
                falls == 0
                and timeouts == 0
                and collision_overflow == 0
                and progress >= distance * 0.8
                and error < max(0.45, args.speed * 0.15)
                and abs(steady - args.speed) < 0.25
                and lateral < 2.5
                and stop < 0.25
                and stop_yaw < 0.25
            )
            result = dict(
                kind=kind,
                seed=seed,
                difficulty=args.difficulty,
                target_speed=args.speed,
                action_scale=float(cfg.action_scale),
                gait_yaw_gain=float(cfg.get("gait_yaw_gain", 1.0)),
                gait_static_idle=args.static_idle,
                zero_actions=args.zero_actions,
                steady_speed=steady,
                requested_distance=distance,
                course_size_m=[field.half_x * 2, field.half_y * 2],
                passed=bool(passed),
                progress_m=progress,
                forward_mae=error,
                falls=falls,
                timeouts=timeouts,
                collision_overflow=collision_overflow,
                solver_iteration_limit_bits=overflow & ((1 << 9) | (1 << 10)),
                lateral_drift_m=lateral,
                final_stop_speed=stop,
                final_stop_yaw=stop_yaw,
                min_up=float(rows[:, 10].min()),
                min_relative_height=float(rows[:, 9].min()),
                seconds=len(rows) * raw.step_dt,
                model=str(model_path),
                checkpoint=str(args.checkpoint),
                navigation="open_loop"
                if args.open_loop
                else f"waypoint ({distance / 2 + 3:g},0): steering commands only, no root or joint override",
                nominal_limits=args.nominal,
                terrain_parameters=field.regions[0],
            )
            folder = args.output / f"{kind}_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "evaluation.json").write_text(json.dumps(result, indent=2))
            np.savez_compressed(
                folder / "replay.npz",
                qpos=np.array(poses),
                command=np.array(commands),
                observations=np.array(observations),
                actions=np.array(actions),
                velocity=rows[:, [6, 7, 8]],
                model=str(model_path),
                action_scale=float(cfg.action_scale),
                gait_yaw_gain=float(cfg.get("gait_yaw_gain", 1.0)),
                gait_static_idle=args.static_idle,
            )
            with (folder / "trace.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "time",
                        "segment",
                        "target",
                        "x",
                        "y",
                        "z",
                        "vx",
                        "vy",
                        "yaw",
                        "relative_height",
                        "up",
                        "fall",
                        "reward",
                    ]
                )
                w.writerows(traces)
            summary.append(result)
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
            print("TERRAIN_EVAL " + json.dumps(result), flush=True)
            env.close()
            del agent, raw, env
            gc.collect()


if __name__ == "__main__":
    main()
