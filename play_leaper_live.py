"""Prewarmed runtime terrain switching and a paced 60-Hz interpolated view.

Intact physics uses the trained MuJoCo-Warp backend at 120 Hz, policy at 30 Hz.
Only display poses are interpolated; simulator root state is never interpolated.
"""

import argparse
import ctypes
import gc
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.bootstrap import configure_process, prepare_environment_runtime
from instantmimic.envs.leaper.extreme_terrain import KINDS
from instantmimic.envs.leaper.leap_skill import (
    AppliedForceAudit,
    JointOnlyLeap,
    FlightServos,
    FootLoads,
    LeapPhase,
    LeapSkill,
)
from instantmimic.envs.leaper.navigation import Navigator
from instantmimic.envs.leaper.tripod import LEGS
from instantmimic.envs.leaper.tripod_policy import RUN, WALK, LearnedTripod
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime
from instantmimic.rendering.leaper_camera import OrbitCamera
from play_leaper import render_frame, renderer_setup


def interpolate(a, b, alpha):
    out = a + (b - a) * alpha
    qa = a[3:7]
    qb = b[3:7]
    if np.dot(qa, qb) < 0:
        qb = -qb
    out[3:7] = qa * (1 - alpha) + qb * alpha
    out[3:7] /= np.linalg.norm(out[3:7])
    return out


STRAIGHT = Path("data/leaper/policies/contact/checkpoints/agent_iter_80.pt")
STEERING = Path("data/leaper/policies/steering/checkpoints/agent_iter_240.pt")


BEAST = Path("data/leaper/policies/mechanical/checkpoints/agent_iter_40.pt")
BEAST_TURN = Path("data/leaper/policies/mechanical_turn/checkpoints/agent_iter_40.pt")


def default_checkpoint():
    if STEERING.is_file() and STRAIGHT.is_file():
        return STEERING
    return STRAIGHT


def wall_correction(q, yaw, hits):
    """Bias straight travel away from close walls at body height."""
    delta = hits[hits[:, 3] > 0, :3] - q[:3]
    c, s = math.cos(yaw), math.sin(yaw)
    ahead = c * delta[:, 0] + s * delta[:, 1]
    lateral = c * delta[:, 1] - s * delta[:, 0]
    side = lateral[(ahead > 0) & (ahead < 6) & (abs(delta[:, 2]) < 0.65)]
    left = side[side > 0.45].min(initial=3.2)
    right = (-side[side < -0.45]).min(initial=3.2)
    return float(np.clip(0.42 * (left - right), -0.5, 0.5))


def run_speed(kind, nominal, contact):
    return 3.0 if contact and kind == "mixed" else nominal


def flat_clearance(forward, contact=False):
    if contact and forward == 3.5:
        return 0.65
    if contact and forward == -1.5:
        return 0.8
    if forward == 1.5:
        return 0.7
    return 0.8 if 0.0 < forward <= 3.0 else 1.0


def follow_yaw(previous, yaw, dt):
    if previous is None:
        return yaw
    error = math.remainder(yaw - previous, math.tau)
    return previous + error * (-math.expm1(-dt / 0.18))


class MotionPolicy:
    """Blend compatible residual actions before stepping the same physics world."""

    def __init__(self, artifact, env, cfg, checkpoint, action, straight=None):
        def load(path):
            return build_playback_agent_runtime(
                cfg=artifact.semantic_config,
                env=env,
                checkpoint_path=path,
                environment_cfg=cfg,
            ).agent

        self.corner = load(checkpoint)
        partners = {STEERING.resolve(): STRAIGHT, BEAST_TURN.resolve(): BEAST}
        partner = straight or partners.get(checkpoint.resolve())
        self.straight = load(partner) if partner else self.corner
        self.buffer = torch.empty_like(action)

    def policy_mean_into(self, obs, action, weight=0.0):
        if weight >= 1.0 or self.straight is self.corner:
            self.corner.policy_mean_into(obs, action)
        else:
            self.straight.policy_mean_into(obs, action)
            if weight > 0.0:
                self.corner.policy_mean_into(obs, self.buffer)
                action.lerp_(self.buffer, weight)


class Steering:
    """Fixed 30 Hz controller. Coast to the new heading before engaging heading hold."""

    def __init__(self, pursuit=False):
        self.pursuit = pursuit
        self.rate = 0.0
        self.heading = None
        self.coast = 0
        self.mix = 0.0

    def step(self, forward, direction, yaw):
        limit = 0.64 if not forward else 0.4 if abs(forward) >= 3 else 0.46
        if self.pursuit:
            limit = 1.20 if not forward else 0.72 if abs(forward) >= 3 else 0.90
        if direction:
            self.coast = 12
            self.heading = None
            target = direction * limit
        elif self.coast or not forward:
            self.coast = max(0, self.coast - 1)
            self.heading = None
            target = 0.0
        else:
            if self.heading is None:
                self.heading = yaw
            error = math.remainder(self.heading - yaw, math.tau)
            target = max(-0.32, min(0.32, 1.5 * error))
        # Keep the turning policy engaged through a quick left/right reversal.
        self.mix = min(1.0, self.mix + 0.1) if direction else max(0.0, self.mix - 0.075)
        delta = (0.52 if self.pursuit else 0.28) * (target - self.rate)
        step = 0.14 if self.pursuit else 0.052
        self.rate += max(-step, min(step, delta))
        if abs(self.rate - target) < 0.006:
            self.rate = target
        return self.rate


def follow_height(previous, height, dt, *, phase=LeapPhase.READY, last_height=None):
    """Damp strides, but carry the camera with the interpolated jump trajectory."""
    if previous is None:
        return height
    if phase in (LeapPhase.LAUNCH, LeapPhase.AIRBORNE) and last_height is not None:
        # Only damp the residual offset. Filtering the entire ascent/descent
        # repeatedly hits the teleport threshold at normal jump speeds.
        previous += height - last_height
    if abs(height - previous) > 0.6:
        return height
    return height + (previous - height) * math.exp(-dt / 0.10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--straight", type=Path, help="Straight policy paired with the turn checkpoint"
    )
    p.add_argument("--seconds", type=float, default=0.0)
    p.add_argument("--full-speed", action="store_true", help="Use original pursuit speeds on all terrain")
    p.add_argument("--field-checkpoint", type=Path, help="Direct policy for non-flat outdoor maps")
    p.add_argument("--steps-checkpoint", type=Path, help="AMP policy for ramps, stairs, blocks and ridges")
    p.add_argument("--flat-policy", action="store_true", help="One flat scene with the checkpoint's native pose and no training noise")
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--joint-only-leap", action="store_true",
        help="Experimental flat-ground four-leg leap without applied body forces",
    )
    p.add_argument(
        "--leap-audit", action="store_true",
        help="Run a headless paired flat-ground flight/landing diagnostic",
    )
    p.add_argument(
        "--tripod-demo", choices=LEGS, help="Run, lose one leg, then hand back control"
    )
    p.add_argument("--original-motion", action="store_true")
    p.add_argument("--no-lod", action="store_true")
    p.add_argument(
        "--yaw-gain",
        type=float,
        default=None,
        help="Gait turning calibration for Feedback policies",
    )
    p.add_argument(
        "--profile",
        type=Path,
        default=Path("workspaces/leaper/extreme/live_profile.json"),
    )
    p.add_argument("--auto", action="store_true", help="Navigate the indoor course")
    p.add_argument("--goal", nargs=2, type=float, default=(84., 0.), metavar=("X","Y"))
    p.add_argument("--show-cloud", action="store_true")
    p.add_argument("--kind", choices=(*KINDS, "indoor"), default="mixed")
    a = p.parse_args()
    if a.steps_checkpoint and not a.field_checkpoint:
        p.error("--steps-checkpoint requires --field-checkpoint")
    if a.field_checkpoint and (a.flat_policy or a.auto or a.tripod_demo or a.joint_only_leap):
        p.error("--field-checkpoint requires outdoor four-leg playback")
    if a.flat_policy:
        a.kind = "flat"
        if a.auto or a.tripod_demo or a.joint_only_leap:
            p.error("--flat-policy is for manual flat four-leg playback")
    if (a.joint_only_leap or a.leap_audit) and (
        a.kind != "flat" or a.auto or a.tripod_demo or a.self_test
    ):
        p.error("Joint-only leap and leap audit require flat terrain and four legs")
    if a.leap_audit:
        from scripts.audit_joint_leap import run

        run(a.straight or a.checkpoint)
        return
    if a.auto:
        a.kind = "indoor"
    configure_process()
    prepare_environment_runtime()
    checkpoint = a.checkpoint or default_checkpoint()
    artifact = load_artifact_playback_runtime(
        checkpoint, num_envs=1, use_cuda_graph=True
    )
    action = torch.zeros((1, 12), device="cuda")
    if a.yaw_gain is None:
        a.yaw_gain = artifact.execution_config.env.get("gait_yaw_gain", 6.0)
    contact = artifact.execution_config.env.get("contact_cost", False)
    pursuit = artifact.execution_config.env.get("pursuit", False)
    limit_posture = a.field_checkpoint and artifact.execution_config.env.get("posture_model") and not a.full_speed
    if limit_posture:
        from instantmimic.envs.leaper.posture import posture_speed
    walk, run = (2.2, 5.4) if pursuit else (1.5, 3.5)
    reverse_speed = 1.8 if pursuit else walk
    if a.flat_policy and not a.full_speed:
        walk, run, reverse_speed = 1.5, 3.8, 1.4
    kinds = ("flat",) if a.joint_only_leap or a.flat_policy else tuple(KINDS)
    predator = bool(artifact.execution_config.env.get("predator_stride", 0))
    indoor_path = Path("data/leaper/policies/feral/checkpoints/agent_iter_180.pt") if predator else Path("data/leaper/policies/navigator/checkpoints/agent_iter_60.pt")
    single_policy = a.field_checkpoint == checkpoint and not a.steps_checkpoint
    if single_policy:
        kinds += ("indoor",)
    elif not a.field_checkpoint and not a.flat_policy and not a.joint_only_leap and artifact.execution_config.env.get("cloud", False) and indoor_path.is_file():
        kinds += ("indoor",)
    if a.kind not in kinds:
        p.error("Indoor terrain requires play.cmd pursuit and the indoor checkpoint")
    detail = "joint-only hop / flat" if a.joint_only_leap else "1-9 terrain"
    if a.flat_policy:
        detail = "AMP / WASD / Space leap"
    window = f"Leaper | W/S {walk:g}m/s | Shift+W up to {run:g}m/s | {detail} | R reset | Esc exit"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    orbit = OrbitCamera()
    cv2.setMouseCallback(window, orbit.mouse)
    pool = []
    switches = deque(maxlen=256)
    times = deque(maxlen=7200)
    intervals = deque(maxlen=7200)
    rough_path = a.field_checkpoint or Path("data/leaper/policies/rough/checkpoints/agent_iter_480.pt")
    rough_runtimes = {}
    rough_agents = {}
    if single_policy:
        rough_runtimes[checkpoint] = artifact
    field_agent = None
    agent = None
    pending_env = None
    pending_bundle = None
    load_start = time.perf_counter()
    try:
        for i, kind in enumerate(kinds):
            screen = np.full((720, 960, 3), (25, 30, 28), dtype=np.uint8)
            cv2.putText(
                screen,
                f"Preparing terrain {i + 1}/{len(kinds)}: {kind}",
                (85, 330),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (210, 230, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                screen,
                "Maps and CUDA graphs are warmed once for instant switching.",
                (85, 375),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (170, 190, 180),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window, screen)
            if (
                cv2.pollKey() & 255 == 27
                or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            ):
                return
            indoor = kind == "indoor"
            rough = predator and not indoor and kind != "flat"
            terrain_policy = (
                a.steps_checkpoint
                if a.steps_checkpoint and kind in ("ramps", "stairs", "blocks", "ridges")
                else rough_path
            )
            runtime = artifact
            if indoor and not single_policy:
                runtime = load_artifact_playback_runtime(
                    indoor_path, num_envs=1, use_cuda_graph=True
                )
            elif rough and (kind != "mixed" or a.field_checkpoint):
                if terrain_policy not in rough_runtimes:
                    rough_runtimes[terrain_policy] = load_artifact_playback_runtime(
                        terrain_policy, num_envs=1, use_cuda_graph=True
                    )
                runtime = rough_runtimes[terrain_policy]
            cfg = runtime.execution_config.env.copy()
            with open_dict(cfg):
                terrain_file = ("feral" if predator else "navigator") if indoor else kind
                cfg.sim.mjcf_path = str(
                    Path(f"data/leaper/terrain/live_{terrain_file}.xml").resolve()
                )
                cfg.terrain_family = 0 if indoor else i
                if single_policy:
                    cfg.display_cloud = True
                # Flat ground allows a longer reach without clipping terrain edges.
                if a.flat_policy or a.field_checkpoint:
                    cfg.push_prob = cfg.obs_noise_std = 0.0
                    cfg.action_gain_range = cfg.mass_range = cfg.friction_range = 0.0
                elif predator and kind == "flat":
                    cfg.predator_stride = 1.65
                cfg.scale_swing = (
                    kind == "flat"
                    and not a.flat_policy and not a.field_checkpoint and not a.original_motion
                    and any(name in artifact.semantic_config.task for name in ("Feedback", "Mechanical"))
                )
                cfg.episode_length_s = 600.0
                cfg.pounce_prob = 0.0
                cfg.record_leap = True
                if "Feedback" in artifact.semantic_config.task:
                    cfg.gait_yaw_gain = a.yaw_gain
                    cfg.gait_static_idle = True
            env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)
            pending_env = env
            raw = env.unwrapped
            raw.set_spawn(-9, 0, 0)
            raw.set_command()
            obs, _ = env.reset()
            if indoor and single_policy:
                agent = field_agent
            elif indoor:
                agent = MotionPolicy(runtime, env, cfg, indoor_path, action)
            elif rough and kind == "mixed" and not a.field_checkpoint:
                # The original field policy tracked heading better on combined slopes.
                agent = field_agent
            elif rough:
                if terrain_policy not in rough_agents:
                    rough_agents[terrain_policy] = MotionPolicy(runtime, env, cfg, terrain_policy, action)
                agent = rough_agents[terrain_policy]
            elif agent is None:
                agent = MotionPolicy(artifact, env, cfg, checkpoint, action, straight=a.straight)
                field_agent = agent
                if single_policy:
                    rough_agents[checkpoint] = agent
            with torch.inference_mode():
                for _ in range(4):
                    agent.policy_mean_into(obs["policy"], action)
                    obs, *_ = env.step(action)
            obs, _ = env.reset()
            q = raw.qpos[0].cpu().numpy().copy()
            bundle = renderer_setup(cfg.sim.mjcf_path, terrain_lod=not a.no_lod)
            pending_bundle = bundle
            if indoor:
                bundle[3].geomgroup[4] = 1
            render_frame(bundle, q, "warmup", 0.0)
            pool.append(
                dict(
                    kind=kind,
                    agent=agent,
                    rough=rough,
                    path=cfg.sim.mjcf_path,
                    env=env,
                    raw=raw,
                    motors=FlightServos.from_warp(raw),
                    loads=FootLoads(raw),
                    obs=obs,
                    bundle=bundle,
                    prev=q.copy(),
                    q=q.copy(),
                )
            )
            pending_env = None
            pending_bundle = None
        loading = time.perf_counter() - load_start
        selected = kinds.index(a.kind)
        if a.kind == "indoor":
            orbit.select(1)
        scene = pool[selected]
        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        camera_z = None
        damaged = None
        tripod_steps = tripod_falls = 0
        demo = a.tripod_demo
        auto = a.auto
        navigator = Navigator(scene["raw"], a.goal) if a.kind == "indoor" and not single_policy else None
        jump_requested = False
        blocked_until = 0.
        old_keys = set()
        steering = Steering(pursuit)
        leap_type = JointOnlyLeap if a.joint_only_leap else LeapSkill
        leap = leap_type(pursuit=pursuit, predator=predator, rough=scene["rough"])
        force_audit = AppliedForceAudit(scene["raw"]) if a.joint_only_leap else None
        camera_yaw = None
        start = time.perf_counter()
        physics_deadline = start
        physics_steps = 0
        clock_resyncs = 0
        deadline = start
        last_view = start
        last_height = None
        last = start
        frame = 0
        smooth_frame_seconds = 1 / 60
        falls = 0
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.inference_mode():
                while True:
                    now = time.perf_counter()
                    elapsed = now - start
                    if a.seconds > 0 and elapsed >= a.seconds:
                        break
                    keys = set()
                    shift = False
                    hwnd = user32.FindWindowW(None, window)
                    if hwnd and user32.GetForegroundWindow() == hwnd:
                        keys = {
                            k
                            for k in "WASDRZXCVN1234567890"
                            if user32.GetAsyncKeyState(ord(k)) & 0x8000
                        }
                        if user32.GetAsyncKeyState(0x20) & 0x8000:
                            keys.add("SPACE")
                        shift = bool(user32.GetAsyncKeyState(16) & 0x8000)
                        if user32.GetAsyncKeyState(27) & 0x8000:
                            break
                    target = selected
                    for i in range(len(kinds)):
                        if str((i + 1) % 10) in keys - old_keys:
                            target = i
                    if demo and keys:
                        demo = None
                    if demo:
                        # Script only the keys, preserving the live policy and physics handoff.
                        demo_time = physics_steps / 30
                        if demo_time < 7:
                            keys = {"W"}
                            shift = True
                            if demo_time >= 2 and damaged is None:
                                keys.add("ZXCV"[LEGS.index(demo)])
                            if 4 <= demo_time < 6:
                                keys.add("A")
                        else:
                            demo = None
                    if a.self_test:
                        target = int(elapsed // 1.0) % (len(kinds) if single_policy else min(9, len(kinds)))
                        keys = {"W"}
                        shift = int(elapsed) % 2 == 1
                    t = time.perf_counter()
                    if target != selected or "R" in keys - old_keys:
                        scene["motors"].restore()
                        if damaged is not None:
                            damaged.show_leg(scene["bundle"][0], True)
                            damaged = None
                        orbit.select(1 if kinds[target] == "indoor" else orbit.index)
                        camera_z = None
                        selected = target
                        scene = pool[selected]
                        leap.rough = scene["rough"]
                        navigator = Navigator(scene["raw"], a.goal) if kinds[selected]=="indoor" and not single_policy else None
                        auto = a.auto and navigator is not None
                        jump_requested = False
                        scene["raw"].set_command()
                        scene["obs"], _ = scene["env"].reset()
                        q = scene["raw"].qpos[0].cpu().numpy().copy()
                        scene["q"] = q
                        scene["prev"] = q.copy()
                        steering = Steering(pursuit)
                        leap.reset()
                        wp.to_torch(scene["raw"].mjw_data.qfrc_applied).zero_()
                        camera_yaw = None
                        physics_deadline = time.perf_counter()
                        switches.append(
                            dict(
                                kind=scene["kind"],
                                time_s=elapsed,
                                reset_ms=(time.perf_counter() - t) * 1000,
                            )
                        )
                    if damaged is None and not a.joint_only_leap and not a.flat_policy and not a.field_checkpoint:
                        for key, leg in zip("ZXCV", LEGS, strict=True):
                            if key in keys - old_keys:
                                damaged = LearnedTripod(
                                    scene["path"],
                                    leg,
                                    scene["q"],
                                    scene["raw"].qvel[0].cpu().numpy(),
                                )
                                damaged.show_leg(scene["bundle"][0], False)
                                tripod_motors = FlightServos.from_mujoco(damaged)
                                tripod_loads = FootLoads(damaged)
                                tipped = False
                                physics_deadline = time.perf_counter()
                                break
                    if navigator is not None and "N" in keys - old_keys:
                        auto = not auto
                        navigator = Navigator(scene["raw"], a.goal)
                    if damaged is not None or keys.intersection("WASD"):
                        auto = False
                    jump_requested |= "SPACE" in keys - old_keys
                    old_keys = keys.copy()
                    physics_ms = 0.0
                    if time.perf_counter() - physics_deadline > 0.25:
                        physics_deadline = time.perf_counter()
                        clock_resyncs += 1
                    while time.perf_counter() >= physics_deadline:
                        raw = scene["raw"]
                        q = scene["q"]
                        qw, qx, qy, qz = q[3:7]
                        yaw = math.atan2(
                            2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)
                        )
                        forward = (
                            run_speed(scene["kind"], run, contact) if shift else walk
                        ) * int("W" in keys) - reverse_speed * int("S" in keys)
                        turning = ("A" in keys) != ("D" in keys)
                        if pursuit and forward > 4 and turning:
                            forward = 4.35
                        if limit_posture:
                            forward = posture_speed(scene["kind"], forward, turning)
                        if damaged is not None:
                            forward = float(
                                np.clip(forward, -0.9, RUN if shift else WALK)
                            )
                        turn = steering.step(
                            forward, int("A" in keys) - int("D" in keys), yaw
                        )
                        if jump_requested:
                            if navigator is None or (damaged is None and navigator.clear(
                                q, yaw, raw.cloud_cache[0].cpu().numpy()
                            )):
                                leap.rough = scene["rough"] and damaged is None
                                leap.trigger()
                            else:
                                blocked_until = time.perf_counter() + 1.2
                            jump_requested = False
                        if auto:
                            forward, turn = navigator.step(
                                q, yaw, raw.cloud_cache[0].cpu().numpy(), leap
                            )
                        elif (not single_policy and scene["kind"] == "indoor" and forward > 0
                                and not keys.intersection("AD") and damaged is None):
                            turn += wall_correction(q, yaw, raw.cloud_cache[0].cpu().numpy())
                        pt = time.perf_counter()
                        if damaged is not None:
                            wrench, bias, blend = leap.step(
                                scene["q"], damaged.data.qvel,
                                ground_z=damaged.ground(*scene["q"][:2]),
                                support_force=damaged.data.qfrc_constraint[2],
                                foot_loads=tripod_loads.read() if leap.active else None,
                            )
                            damaged.data.qfrc_applied[:6] = wrench
                            tripod_motors.apply(
                                leap, torch.from_numpy(bias[damaged.indices]), damaged.indices
                            )
                            scene["prev"] = scene["q"]
                            scene["q"] = damaged.step(
                                forward * leap.command_gain,
                                float(np.clip(turn, -0.5, 0.5)) * leap.command_gain,
                                flight_bias=bias[damaged.indices] * blend if blend else None,
                            )
                            velocity = damaged.data.qvel[:3]
                            tripod_steps += 1
                            if not tipped and damaged.data.xmat[1, 8] < 0.45:
                                tipped = True
                                tripod_falls += 1
                        else:
                            if raw.clearance_scale is not None:
                                raw.clearance_scale.fill_(
                                    flat_clearance(forward, contact)
                                )
                            raw.allow_high_jump = (not a.self_test) or leap.allow_high_jump
                            ground_z = (
                                float(raw.terrain_state[0, 0].item())
                                if hasattr(raw, "terrain_state")
                                else 0.0
                            )
                            wrench, bias, blend = leap.step(
                                scene["q"], raw.qvel[0].cpu().numpy(), ground_z=ground_z,
                                foot_loads=scene["loads"].read() if leap.active else None,
                                support_force=(
                                    wp.to_torch(raw.mjw_data.qfrc_constraint)[0, 2].item()
                                    if leap.phase == LeapPhase.AIRBORNE else 0.0
                                ),
                            )
                            qfrc = wp.to_torch(raw.mjw_data.qfrc_applied)
                            if force_audit is not None:
                                if np.any(wrench):
                                    raise RuntimeError("Joint-only controller requested a body force")
                                force_audit.check()
                            else:
                                qfrc[0, :6] = torch.as_tensor(
                                    wrench, device=raw.device, dtype=qfrc.dtype
                                )
                            raw.set_command(forward * leap.command_gain, turn * leap.command_gain)
                            raw._get_observations()
                            scene["agent"].policy_mean_into(
                                scene["obs"]["policy"], action, steering.mix
                            )
                            scene["motors"].apply_policy(
                                leap, bias, blend, action, float(raw.cfg.action_scale)
                            )
                            scene["obs"], _, done, truncated, _ = scene["env"].step(
                                action
                            )
                            if force_audit is not None:
                                force_audit.check()
                            falls += int(done.item())
                            scene["prev"] = scene["q"]
                            scene["q"] = raw.qpos[0].cpu().numpy().copy()
                            if done.item() or truncated.item():
                                scene["motors"].restore()
                                camera_z = None
                                scene["prev"] = scene["q"].copy()
                                steering = Steering(pursuit)
                                leap.reset()
                                qfrc.zero_()
                                camera_yaw = None
                            velocity = raw.qvel[0, :3].cpu().numpy()
                        speed = float(np.linalg.norm(velocity[:2]))
                        physics_ms += (time.perf_counter() - pt) * 1000
                        physics_deadline += 1 / 30
                        physics_steps += 1
                    view_time = time.perf_counter()
                    qview = interpolate(
                        scene["prev"],
                        scene["q"],
                        float(
                            np.clip(
                                1 - (physics_deadline - view_time) * 30,
                                0.0,
                                1.0,
                            )
                        ),
                    )
                    rt = time.perf_counter()
                    camera_z = follow_height(
                        camera_z, qview[2], view_time - last_view,
                        phase=leap.phase, last_height=last_height,
                    )
                    last_height = qview[2]
                    w, x, y, z = qview[3:7]
                    view_yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                    camera_yaw = follow_yaw(camera_yaw, view_yaw, view_time - last_view)
                    last_view = view_time
                    img = render_frame(
                        scene["bundle"],
                        qview,
                        f"{(selected + 1) % 10}:{scene['kind']} | target {forward:.1f} m/s | actual {speed:.2f} m/s | {'NO CLEARANCE' if time.perf_counter() < blocked_until else leap.hud_label()}",
                        elapsed,
                        orbit=orbit,
                        cloud=scene["raw"].cloud_cache[0].cpu().numpy()
                        if a.show_cloud and not damaged and getattr(scene["raw"], "cloud_cache", None) is not None
                        else None,
                        camera_yaw=None if a.original_motion else camera_yaw,
                        camera_z=None if a.original_motion else camera_z,
                        title="LEAPER / RL TRIPOD "
                        + damaged.missing.upper()
                        + " LOST | W walk | Shift run | Space leap | R reset"
                        if damaged
                        else (
                            "LEAPER / JOINT-ONLY HOP | Space hop | R reset"
                            if a.joint_only_leap
                            else "LEAPER / DIRECT | WASD move | Shift run | Space leap" if single_policy
                            else "LEAPER / AMP | WASD move | Shift run | Space leap" if a.flat_policy or a.field_checkpoint
                            else "LEAPER / Space leap | Z X C V lose FL FR RL RR"
                        ),
                    )
                    cv2.putText(
                        img,
                        "W/S move   A/D turn   Shift run   Space leap   R reset   Esc exit"
                        if a.flat_policy else "Flat / four legs only | No body-force assist"
                        if a.joint_only_leap
                        else (
                            "1 flat  2 ramps  3 stairs  4 side slope  5 rubble  6 blocks  7 ridges  8 pits  9 mixed"
                            + ("  0 indoor / P cloud" if single_policy else "  0 indoor / N auto" if len(kinds) > 9 else "")
                        ),
                        (15, 699),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (200, 220, 210),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        img,
                        f"{1 / smooth_frame_seconds:.0f} FPS",
                        (850, 29),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (220, 235, 230),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        img, orbit.label(), (15, 673), cv2.FONT_HERSHEY_SIMPLEX,
                        0.46, (235, 238, 220), 1, cv2.LINE_AA,
                    )
                    render_ms = (time.perf_counter() - rt) * 1000
                    pt = time.perf_counter()
                    cv2.imshow(window, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                    key = cv2.pollKey() & 255
                    if key in (ord("p"), ord("P")):
                        a.show_cloud = not a.show_cloud
                    orbit.key(key)
                    if (
                        key == 27
                        or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                    work = (time.perf_counter() - t) * 1000
                    present_ms = (time.perf_counter() - pt) * 1000
                    deadline += 1 / 60
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    elif remaining < -0.25:
                        deadline = time.perf_counter()
                    end = time.perf_counter()
                    interval = (end - last) * 1000
                    smooth_frame_seconds = (
                        0.95 * smooth_frame_seconds + 0.05 * interval / 1000
                    )
                    last = end
                    times.append([physics_ms, render_ms, present_ms, work])
                    intervals.append(interval)
                    frame += 1
        finally:
            if gc_enabled:
                gc.enable()
        arr = np.array(list(times))
        ints = np.array(list(intervals))
        result = dict(
            loading_seconds=loading,
            frames=frame,
            seconds=time.perf_counter() - start,
            fps=frame / (time.perf_counter() - start),
            resolution=[960, 720],
            shadow_size=4096,
            physics_hz=120,
            checkpoint=str(checkpoint),
            field_checkpoint=str(a.field_checkpoint) if a.field_checkpoint else None,
            gait_yaw_gain=a.yaw_gain
            if "Feedback" in artifact.semantic_config.task
            else 1.0,
            gait_static_idle="Feedback" in artifact.semantic_config.task,
            policy_hz=30,
            display_hz=60,
            work_mean_ms=arr.mean(axis=0).tolist(),
            work_p95_ms=np.percentile(arr, 95, axis=0).tolist(),
            frame_p95_ms=float(np.percentile(ints, 95)),
            frame_p99_ms=float(np.percentile(ints, 99)),
            frames_over_25ms=int((ints > 25).sum()),
            metric_window_frames=len(ints),
            metric_window_seconds=float(ints.sum() / 1000),
            falls=falls + tripod_falls,
            tripod_steps=tripod_steps,
            tripod_falls=tripod_falls,
            switches=list(switches),
            raw_work_ms=list(times),
            raw_frame_ms=list(intervals),
            pool_size=len(pool),
            physics_steps=physics_steps,
            simulated_seconds=physics_steps / 30,
            clock_resyncs=clock_resyncs,
            terrain_display="full 0.25m"
            if a.no_lod
            else "0.25m within 22m; 1m far LOD; full collision precision unchanged",
        )
        a.profile.parent.mkdir(parents=True, exist_ok=True)
        a.profile.write_text(json.dumps(result, indent=2))
        print(json.dumps({k: v for k, v in result.items() if not k.startswith("raw_")}))
    finally:
        from instantmimic.rendering.leaper_lod import release

        if pending_bundle is not None:
            release(pending_bundle[0])
            pending_bundle[-1].close()
        if pending_env is not None:
            pending_env.close()
        for s in pool:
            release(s["bundle"][0])
            s["bundle"][-1].close()
            s["env"].close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
