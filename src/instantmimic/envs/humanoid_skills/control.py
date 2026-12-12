"""Coordinate conversion and continuous-state expert/locomotion handoffs."""

from dataclasses import dataclass
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime

from .env import SkillsHumanoidEnv


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _slerp(a, b, t):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return out / np.linalg.norm(out)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    return (np.sin((1.0 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


@dataclass
class CanonicalFrame:
    """Only transform an expert's observation copy; never the physical avatar."""

    yaw: float
    translation: np.ndarray

    @property
    def rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    @classmethod
    def aligned(cls, actual_q, reference_q):
        frame = cls(
            float(yaw_of(actual_q[3:7]) - yaw_of(reference_q[3:7])), np.zeros(3)
        )
        frame.translation = actual_q[:3] - frame.rotation @ reference_q[:3]
        frame.translation[2] = 0.0
        return frame

    def convert(self, q, v):
        q, v = q.copy(), v.copy()
        q[:3] = self.rotation.T @ (q[:3] - self.translation)
        inverse = np.array([np.cos(self.yaw / 2), 0.0, 0.0, -np.sin(self.yaw / 2)])
        root = np.empty(4)
        mujoco.mju_mulQuat(root, inverse, q[3:7])
        q[3:7] = root
        v[:3] = self.rotation.T @ v[:3]
        # MuJoCo free-joint angular qvel is expressed in the body's frame.
        return q, v

    def back_to_world(self, q, v):
        """Inverse of convert: canonical state -> world state of the avatar."""

        q, v = q.copy(), v.copy()
        q[:3] = self.rotation @ q[:3] + self.translation
        forward = np.array([np.cos(self.yaw / 2), 0.0, 0.0, np.sin(self.yaw / 2)])
        root = np.empty(4)
        mujoco.mju_mulQuat(root, forward, q[3:7])
        q[3:7] = root
        v[:3] = self.rotation @ v[:3]
        return q, v

    def steer(self, delta, actual_q):
        anchor = self.rotation.T @ (actual_q[:3] - self.translation)
        self.yaw += delta
        self.translation = actual_q[:3] - self.rotation @ anchor
        self.translation[2] = 0.0


class SkillExpert:
    def __init__(self, checkpoint):
        artifact = load_artifact_playback_runtime(
            checkpoint, num_envs=1, seed=43, use_cuda_graph=True
        )
        self.cfg = artifact.execution_config.env
        with open_dict(self.cfg):
            self.cfg.reset.deterministic = True
            self.cfg.episode_length_s = 600.0
        self.env = gym.make(
            artifact.semantic_config.task, cfg=self.cfg, render_mode=None
        )
        self.raw = self.env.unwrapped
        self.agent = build_playback_agent_runtime(
            cfg=artifact.semantic_config,
            env=self.env,
            checkpoint_path=checkpoint,
            environment_cfg=self.cfg,
        ).agent
        self.env.reset()
        self.q = wp.to_torch(self.raw.mjw_data.qpos)
        self.v = wp.to_torch(self.raw.mjw_data.qvel)
        self.output = torch.zeros((1, 28), device=self.raw.device)
        self.controls = self.raw.motion_ctrl
        self.frames = int(self.raw.motion_frame_count)
        self.motion_qpos = self.raw.motion_qpos
        self.motion_qvel = self.raw.motion_qvel
        self.reference_q = self.motion_qpos[0].cpu().numpy().astype(np.float64)
        self.reference_v = self.motion_qvel[0].cpu().numpy().astype(np.float64)
        self.start_speed = float(np.linalg.norm(self.reference_v[:2]))
        self.ranges = self.raw.joint_range
        self.half_range = 0.5 * (self.ranges[:, 1] - self.ranges[:, 0])
        self.frame = 0
        self.alignment = None
        # A wrapping clip carries its own per-cycle yaw, which would curve the
        # avatar's path. The controller cancels it so the run stays straight.
        loop_quat = getattr(self.raw, "loop_root_quat_tuple", None)
        self.loop_yaw = 0.0 if loop_quat is None else float(yaw_of(np.asarray(loop_quat)))
        # Warped transition clips ship a sidecar that maps their frame index to
        # the phase of the source loop, so a chain can hand over mid-stride.
        self.phase_map = None
        self.end_phase = None
        self.loop_frames = None
        source = getattr(getattr(self.cfg, "motion", None), "source", None)
        if source:
            sidecar = Path(str(source)).with_suffix(".json")
            if sidecar.exists():
                payload = json.loads(sidecar.read_text())
                self.phase_map = payload.get("phase")
                self.end_phase = payload.get("end_phase")
                self.loop_frames = payload.get("loop_frames")

    def start(self, actual_q, frame=0):
        self.frame = int(frame) % self.frames
        self.reference_q = (
            self.motion_qpos[self.frame].cpu().numpy().astype(np.float64)
        )
        self.reference_v = (
            self.motion_qvel[self.frame].cpu().numpy().astype(np.float64)
        )
        self.start_speed = float(np.linalg.norm(self.reference_v[:2]))
        self.alignment = CanonicalFrame.aligned(actual_q, self.reference_q)
        self.raw.actions.zero_()

    def frame_for_phase(self, phase):
        """Frame index whose reference phase is closest to ``phase``."""

        if not self.phase_map:
            return 0
        return int(np.argmin(np.abs(np.asarray(self.phase_map) - float(phase))))

    def spawn_state(self):
        """The current reference frame expressed in the avatar's world frame.

        Clips whose first frame is already sprinting (run: 2.8 m/s) cannot be
        entered from a walking avatar, so the controller seats the avatar in the
        reference start state instead of handing over from locomotion.
        """

        return self.alignment.back_to_world(self.reference_q, self.reference_v)

    def target(self, actual_q, actual_v, steer=0.0, hold=False, advance=True):
        if steer:
            self.alignment.steer(steer / 30.0, actual_q)
        if self.loop_yaw and self.frame > 0 and self.frame % self.frames == 0:
            # A new loop cycle starts here; rotate the canonical frame against
            # the clip's own yaw so the world heading does not drift.
            self.alignment.steer(-self.loop_yaw, actual_q)
        q, v = self.alignment.convert(actual_q, actual_v)
        self.q.copy_(
            torch.as_tensor(q[None], device=self.raw.device, dtype=torch.float32)
        )
        self.v.copy_(
            torch.as_tensor(v[None], device=self.raw.device, dtype=torch.float32)
        )
        frame_used = self.frames - 1 if hold else self.frame
        self.raw.ref_frame_idx.fill_(frame_used)
        # A kinematics-only refresh leaves velocity/contact-derived buffers from
        # whatever state the expert environment last simulated, so the policy
        # would read a state that never existed. Run the full forward.
        self.raw._run_mjw_forward()
        obs = self.raw._get_observations()
        self.agent.policy_mean_into(obs["policy"], self.output)
        self.output.clamp_(-1.0, 1.0)
        self.raw.actions.copy_(self.output)
        if not hold and advance:
            self.frame += 1
        # The environment applies motion_ctrl[ref_frame_idx], the frame the
        # observation was built from. Using the incremented index here would
        # drive the avatar one frame ahead of the policy's own reference.
        target = (
            self.controls[frame_used % self.frames] + self.output[0] * self.half_range
        )
        return torch.clamp(target, self.ranges[:, 0], self.ranges[:, 1])

    def close(self):
        self.env.close()


class HumanoidSkillsController:
    """All skills act on one persistent physical qpos/qvel through PD forces."""

    def __init__(
        self,
        manifest,
        force_spawn=False,
        skip_prepare=False,
        return_fade=15,
        settle_steps=0,
        settle_forward=0.4,
        ramp_frames=18,
        hold_frames=0,
        ramp_accelerating=False,
        accelerate_threshold=1.5,
        accelerate_ramp_frames=45,
        run_fade=1,
        wind_down=True,
        wind_down_divisor=2,
        chain_spawn=True,
        command_slew=0.03,
        spawn_blend_frames=12,
        recover=True,
        recover_frames=24,
        recover_after=20,
    ):
        self.manifest = manifest
        self.force_spawn = force_spawn
        self.skip_prepare = skip_prepare
        self.return_fade = return_fade
        self.settle_steps = settle_steps
        self.settle_forward = settle_forward
        self.settle_remaining = 0
        self.ramp_frames = ramp_frames
        self.hold_frames = hold_frames
        self.ramp_accelerating = ramp_accelerating
        self.accelerate_threshold = accelerate_threshold
        self.accelerate_ramp_frames = accelerate_ramp_frames
        self.run_fade = run_fade
        self.wind_down = wind_down
        self.wind_down_divisor = wind_down_divisor
        self.chain_spawn = chain_spawn
        self.recover = recover
        self.recover_frames = recover_frames
        self.recover_after = recover_after
        self.down_steps = 0
        self.recover_from = None
        self.recover_to = None
        self.accelerating = False
        self.chained_request = False
        self.chained_active = False
        self.command_forward = 0.0
        self.command_slew = command_slew
        self.spawn_blend_frames = spawn_blend_frames
        self.spawn_from = None
        self.spawn_to = None
        self.ball_slices = []
        checkpoint = Path(manifest["locomotion"])
        artifact = load_artifact_playback_runtime(
            checkpoint, num_envs=1, seed=43, use_cuda_graph=True
        )
        cfg = artifact.execution_config.env
        self.experts = {
            name: SkillExpert(path) for name, path in manifest["skills"].items()
        }
        # Optional transition clips: run_accel enters the sprint from walking
        # speed, run_decel leaves it slowly enough for locomotion to take over.
        chain = manifest.get("run_chain") or {}
        self.chain_entry = {}
        self.chain_exit = {}
        self.chain_successor = {}
        entry = chain.get("entry")
        leave = chain.get("exit")
        if entry and entry in self.experts and "run" in self.experts:
            self.chain_entry["run"] = entry
            self.chain_successor[entry] = "run"
        if leave and leave in self.experts and "run" in self.experts:
            self.chain_exit["run"] = leave
        walk_chain = manifest.get("walk_chain") or {}
        walk_exit = walk_chain.get("exit")
        if walk_exit and walk_exit in self.experts:
            self.chain_exit["walk"] = walk_exit
        self.chain_names = {"run"}
        self.chain_names.update(self.chain_entry.values())
        self.chain_names.update(self.chain_exit.values())
        # Skills listed here take over from the standing avatar instead of being
        # seated in their reference start state.
        self.continuous_skills = set(manifest.get("continuous") or ())
        skill_cfg = next(iter(self.experts.values())).cfg
        with open_dict(cfg):
            cfg.sim.mjcf_path = manifest.get(
                "body", "data/humanoid/mjcf/humanoid_pd_hands_collide.xml"
            )
            # A fallen avatar touches the floor with far more than 16 contacts;
            # with the inherited limit the dropped contacts let it sink through.
            cfg.sim.njmax, cfg.sim.nconmax = 256, 64
            cfg.sim.render_interval = 4
            # The skill policies were trained with the imitation solver settings.
            # A different solver iteration count drifts the avatar off the
            # reference over repeated loops until it leaves the trained tube.
            cfg.sim.iterations = int(skill_cfg.sim.iterations)
            cfg.sim.ls_iterations = int(skill_cfg.sim.ls_iterations)
            cfg.episode_length_s = 600.0
            cfg.preserve_sim_visual_assets = True
            # Playback must start from the standing pose even when the policy
            # was trained with recovery perturbations.
            if "reset" not in cfg:
                cfg.reset = {}
            cfg.reset.pose_noise_std = 0.0
            cfg.reset.joint_velocity_noise_std = 0.0
            cfg.reset.root_position_noise_std = 0.0
            cfg.reset.root_yaw_noise_std = 0.0
            cfg.reset.root_velocity_noise_std = 0.0
        self.env = SkillsHumanoidEnv(cfg, render_mode=None)
        self.raw = self.env
        self.ball_slices = [
            slice(
                int(self.raw.model.jnt_qposadr[j]), int(self.raw.model.jnt_qposadr[j]) + 4
            )
            for j in range(self.raw.model.njnt)
            if self.raw.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL
        ]
        self.agent = build_playback_agent_runtime(
            cfg=artifact.semantic_config,
            env=self.env,
            checkpoint_path=checkpoint,
            environment_cfg=cfg,
        ).agent
        # Optional second locomotion policy that can physically stand up from
        # the floor. It shares the observation layout, so the controller swaps
        # agents instead of environments.
        self.getup_agent = None
        self.using_getup = False
        self.upright_steps = 0
        self.getup_steps = 0
        getup_checkpoint = manifest.get("getup")
        if getup_checkpoint:
            self.getup_agent = build_playback_agent_runtime(
                cfg=artifact.semantic_config,
                env=self.env,
                checkpoint_path=getup_checkpoint,
                environment_cfg=cfg,
            ).agent
        self.action = torch.zeros((1, 28), device=self.raw.device)
        self.events = []
        self.reset()

    def reset(self):
        self.raw.set_command()
        self.obs, _ = self.env.reset()
        self.mode, self.pending, self.active = "walk", None, None
        self.phase_step, self.total_steps = 0, 0
        self.settle_remaining = 0
        self.launch_states = {}
        self.source_ctrl = self.raw.default_ctrl.clone()

    def request(self, skill):
        if skill not in self.experts:
            raise ValueError(skill)
        if self.mode in ("walk", "brake"):
            self.pending = skill
            self.chained_request = skill in self.chain_entry
            self.mode = "brake"
            self.phase_step = 0
            return True
        return False

    def _state(self):
        return (
            self.raw.qpos[0].cpu().numpy().astype(np.float64),
            self.raw.qvel[0].cpu().numpy().astype(np.float64),
        )

    def _seat(self, expert):
        """Seat the avatar in the expert's current reference state.

        The transition clips end on a state that already matches the next
        clip's phase, so this is visually seamless, and the next policy starts
        exactly inside its training distribution.
        """

        spawn_q, spawn_v = expert.spawn_state()
        self.raw.qpos[0].copy_(
            torch.as_tensor(spawn_q, device=self.raw.device, dtype=torch.float32)
        )
        self.raw.qvel[0].copy_(
            torch.as_tensor(spawn_v, device=self.raw.device, dtype=torch.float32)
        )
        self.raw._run_mjw_forward()
        q, _ = self._state()
        expert.start(q, expert.frame)
        return q

    def _calm_reference(self, amplitude=0.3, blend=0.6):
        """Reset the locomotion reference before a handback.

        While a skill runs the locomotion command is zero, so the gait reference
        stops advancing but keeps its last amplitude. Handing back with a
        full-amplitude march makes the policy lunge: measured 0.28 -> 1.53 m/s
        and the avatar sinks and falls. Starting from a small amplitude matches
        the slow command the handback uses.
        """

        state = self.raw.reference_state
        state[0, 1] = blend
        state[0, 3] = amplitude
        state[0, 4] = 1.0

    def _begin_recover(self, q):
        """Start raising a fallen avatar back to standing where it lies.

        The locomotion policy was never trained to get up from the floor, so a
        fallen avatar stays down forever. This interpolates the state to the
        standing pose over a few frames at the current position and heading,
        then hands control back to locomotion.
        """

        standing = self.raw.default_q.detach().cpu().numpy().astype(np.float64)
        target = standing.copy()
        target[0], target[1] = q[0], q[1]
        yaw = yaw_of(q[3:7])
        heading = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        root = np.empty(4)
        mujoco.mju_mulQuat(root, heading, standing[3:7])
        target[3:7] = root
        self.recover_from = q.copy()
        self.recover_to = target
        self.active, self.pending = None, None
        self.mode, self.phase_step = "recover", 0
        self.events.append({"event": "recover_start", "step": self.total_steps})

    def _recover_step(self):
        alpha = min(1.0, (self.phase_step + 1) / self.recover_frames)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        q = (1.0 - alpha) * self.recover_from + alpha * self.recover_to
        # Interpolate the root orientation on the sphere, not componentwise.
        q[3:7] = _slerp(self.recover_from[3:7], self.recover_to[3:7], alpha)
        for sl in self.ball_slices:
            quat = q[sl]
            norm = np.linalg.norm(quat)
            if norm > 1e-8:
                q[sl] = quat / norm
        self.raw.qpos[0].copy_(
            torch.as_tensor(q, device=self.raw.device, dtype=torch.float32)
        )
        self.raw.qvel[0].zero_()
        self.raw._run_mjw_forward()

    def _spawn_blend_step(self):
        """Ease the avatar from its current pose into the skill's start state."""

        alpha = min(1.0, (self.phase_step + 1) / self.spawn_blend_frames)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        q = (1.0 - alpha) * self.spawn_from + alpha * self.spawn_to
        q[3:7] = _slerp(self.spawn_from[3:7], self.spawn_to[3:7], alpha)
        for sl in self.ball_slices:
            quat = q[sl]
            norm = np.linalg.norm(quat)
            if norm > 1e-8:
                q[sl] = quat / norm
        self.raw.qpos[0].copy_(
            torch.as_tensor(q, device=self.raw.device, dtype=torch.float32)
        )
        self.raw.qvel[0].zero_()
        self.raw._run_mjw_forward()

    def step(self, forward=0.0, yaw=0.0, run=False):
        q, v = self._state()
        speed = float(np.linalg.norm(v[:2]))
        upright_cos = 1 - 2 * (q[4] * q[4] + q[5] * q[5])
        down = upright_cos < 0.3 and q[2] < 0.55
        if self.getup_agent is not None:
            # Physical get-up: hand the fallen avatar to the get-up policy and
            # take locomotion back once it is standing again.
            if down:
                if not self.using_getup:
                    self.using_getup = True
                    self.getup_steps = 0
                    self.active, self.pending = None, None
                    self.mode = "walk"
                    self.events.append(
                        {"event": "getup_start", "step": self.total_steps}
                    )
                self.getup_steps += 1
                self.upright_steps = 0
            elif self.using_getup:
                standing = upright_cos > 0.8 and q[2] > 0.7
                self.upright_steps = self.upright_steps + 1 if standing else 0
                if self.upright_steps >= 15:
                    self.using_getup = False
                    self.events.append(
                        {"event": "getup_done", "step": self.total_steps}
                    )
        if self.recover and self.mode != "recover" and not self.using_getup:
            self.down_steps = self.down_steps + 1 if down else 0
            if self.down_steps >= self.recover_after:
                self.down_steps = 0
                self._begin_recover(q)
        elif self.recover and self.using_getup and self.getup_steps > 450:
            # The get-up policy failed to stand up within 15 s; fall back to the
            # kinematic raise so the session is never stuck.
            self.using_getup = False
            self.down_steps = 0
            self._begin_recover(q)
        if self.mode == "walk" and run and forward > 0.1:
            self.request("run")
        if (
            self.mode == "walk"
            and not run
            and forward <= 0.1
            and speed > 0.3
            and self.chain_exit.get("walk")
        ):
            # The locomotion policy cannot stop: asked to hold zero speed while
            # still moving it topples. Hand the walk to the stop clip instead.
            stop_expert = self.experts[self.chain_exit["walk"]]
            stop_expert.start(q, 0)
            if self.chain_spawn:
                self._seat(stop_expert)
            self.active = self.chain_exit["walk"]
            self.mode, self.phase_step = "execute", -1
            self.events.append({"event": "walk_stop", "step": self.total_steps})
        if (
            self.mode == "execute"
            and self.active == "run"
            and (not run or forward <= 0.1)
        ):
            self.events.append({"event": "run_release", "step": self.total_steps})
            leave = self.chain_exit.get("run")
            if leave:
                # Hand the sprint to the deceleration clip at the same stride
                # phase, so the pose matches and the avatar slows down before
                # locomotion takes over.
                run_expert = self.experts["run"]
                phase = run_expert.frame % run_expert.frames
                decel = self.experts[leave]
                q_now, _ = self._state()
                decel.start(q_now, decel.frame_for_phase(phase))
                if self.chain_spawn:
                    self._seat(decel)
                self.active = leave
                self.events.append(
                    {
                        "event": "skill_chain",
                        "from": "run",
                        "to": leave,
                        "step": self.total_steps,
                    }
                )
            else:
                self.mode, self.phase_step = "return", 0
        if self.mode == "brake":
            upright = 1 - 2 * (q[4] * q[4] + q[5] * q[5])
            requested = self.pending
            target = self.chain_entry.get(requested, requested)
            chained = target != requested
            pending_expert = self.experts[target]
            # A skill whose reference is already moving (run) must not be
            # entered from a standstill: braking first makes the avatar stop and
            # then teleport. Either ramp in while walking (measured not to work
            # for a 2.1 m/s gap) or seat the avatar immediately, mid-stride.
            gap = pending_expert.start_speed - speed
            accelerating = self.ramp_accelerating and gap > self.accelerate_threshold
            immediate_spawn = (
                self.force_spawn
                and not accelerating
                and not chained
                and gap > self.accelerate_threshold
            )
            settled = speed < 0.15
            if (
                (accelerating or immediate_spawn or settled or chained)
                and upright > 0.8
                and q[2] > 0.65
                and self.phase_step >= (1 if chained else 12)
            ):
                self.active, self.pending = target, None
                expert = self.experts[self.active]
                self.accelerating = accelerating
                self.chained_active = chained
                expert.start(q)
                spawn = (
                    (self.force_spawn or expert.start_speed - speed > 1.0)
                    and not accelerating
                    and not chained
                    and target not in self.continuous_skills
                )
                if spawn:
                    spawn_q, spawn_v = expert.spawn_state()
                    if self.spawn_blend_frames > 0:
                        # Ease the avatar into the reference start state instead
                        # of teleporting: the pose is interpolated over a few
                        # frames and the expert starts once it has arrived.
                        self.spawn_from = q.copy()
                        self.spawn_to = spawn_q.copy()
                        self.events.append(
                            {
                                "event": "skill_spawn",
                                "skill": self.active,
                                "step": self.total_steps,
                                "reference_speed": expert.start_speed,
                            }
                        )
                        self.mode, self.phase_step = "spawn_blend", -1
                        self.events.append(
                            {
                                "event": "skill_start",
                                "skill": self.active,
                                "step": self.total_steps,
                            }
                        )
                        return self._state()
                    self.raw.qpos[0].copy_(
                        torch.as_tensor(
                            spawn_q, device=self.raw.device, dtype=torch.float32
                        )
                    )
                    self.raw.qvel[0].copy_(
                        torch.as_tensor(
                            spawn_v, device=self.raw.device, dtype=torch.float32
                        )
                    )
                    self.raw._run_mjw_forward()
                    q, v = self._state()
                    expert.start(q)
                    self.events.append(
                        {
                            "event": "skill_spawn",
                            "skill": self.active,
                            "step": self.total_steps,
                            "reference_speed": expert.start_speed,
                        }
                    )
                self.source_ctrl = wp.to_torch(self.raw.mjw_data.ctrl)[0].clone()
                self.launch_states[self.active] = expert.alignment.convert(q, v)
                if (
                    self.skip_prepare
                    and self.events
                    and self.events[-1]["event"] == "skill_spawn"
                ):
                    # The 18-frame prepare freezes the expert's reference clock
                    # while physics keeps moving, so a spawned avatar would be
                    # 0.6 s out of phase at execute. Start the clip immediately.
                    self.mode, self.phase_step = "execute", -1
                else:
                    self.mode, self.phase_step = "prepare", 0
                self.events.append(
                    {
                        "event": "skill_start",
                        "skill": self.active,
                        "step": self.total_steps,
                    }
                )
            elif self.phase_step > 120:
                self.events.append(
                    {
                        "event": "start_rejected_unstable",
                        "skill": self.pending,
                        "step": self.total_steps,
                    }
                )
                self.mode, self.pending = "walk", None
        walking = self.mode == "walk"
        if self.using_getup:
            # Stand up first: no locomotion command while the get-up policy runs.
            self.raw.set_command(0.0, 0.0)
        elif walking and self.settle_remaining > 0:
            # The locomotion policy is only stable around 0.7 m/s, so it gets a
            # short window at a safe speed to absorb the skill's momentum.
            self.raw.set_command(self.settle_forward, 0.0)
            self.settle_remaining -= 1
        elif self.mode == "brake" and self.chained_request:
            # A transition clip starts at walking speed, so the avatar keeps
            # walking into it instead of braking to a standstill first.
            self.raw.set_command(forward, yaw)
        elif self.mode == "return" and self.active in self.chain_names:
            # The locomotion policy stops poorly: asked to stand still while the
            # avatar is still moving, it collapses mid-blend. Keep it stepping.
            self.raw.set_command(self.settle_forward, 0.0)
        else:
            # The locomotion policy stops poorly: an abrupt zero command while
            # the avatar is still moving topples it, so the command ramps down.
            target_forward = forward if walking else 0.0
            step = float(
                np.clip(
                    target_forward - self.command_forward,
                    -self.command_slew,
                    self.command_slew,
                )
            )
            self.command_forward += step
            self.raw.set_command(
                self.command_forward, yaw if walking else 0.0
            )
        self.raw._get_observations()
        agent = self.getup_agent if self.using_getup else self.agent
        agent.policy_mean_into(self.obs["policy"], self.action)
        if self.mode == "prepare":
            expert = self.experts[self.active]
            if self.chained_active:
                # A transition clip already starts at walking speed and pose, so
                # a ramp would burn its first frames and hand over a reference
                # that has already accelerated away from the avatar.
                ramp = 1
            else:
                ramp = (
                    self.accelerate_ramp_frames
                    if self.accelerating
                    else self.ramp_frames
                )
            alpha = min(1.0, (self.phase_step + 1) / ramp)
            alpha = alpha * alpha * (3 - 2 * alpha)
            # The expert's reference clock keeps running during the ramp. A
            # frozen clock leaves the avatar 0.6 s out of phase when execute
            # starts, which is outside the policy's training distribution.
            expert_target = expert.target(q, v, 0.0)
            target = torch.lerp(self.source_ctrl, expert_target, alpha)
            self.raw.external_ctrl[0].copy_(target)
            self.raw.external_weight.fill_(1.0)
            if self.phase_step >= ramp - 1:
                self.mode, self.phase_step = "execute", -1
        elif self.mode == "execute":
            expert = self.experts[self.active]
            finished = self.active != "run" and expert.frame >= expert.frames - 1
            self.raw.external_ctrl[0].copy_(
                expert.target(q, v, 0.0, hold=finished)
            )
            self.raw.external_weight.fill_(1.0)
            if finished:
                successor = self.chain_successor.get(self.active)
                if successor:
                    # The transition clip ended: continue into the sprint at the
                    # stride phase it reached, so pose and speed match.
                    next_expert = self.experts[successor]
                    phase = expert.end_phase if expert.end_phase is not None else 0.0
                    frame = int(round(phase)) % next_expert.frames
                    q_now, _ = self._state()
                    next_expert.start(q_now, frame)
                    if self.chain_spawn:
                        self._seat(next_expert)
                    self.events.append(
                        {
                            "event": "skill_chain",
                            "from": self.active,
                            "to": successor,
                            "frame": frame,
                            "step": self.total_steps,
                        }
                    )
                    self.active = successor
                else:
                    self.mode, self.phase_step = "hold", -1
        elif self.mode == "hold":
            # The clip's last frame is a standing pose, so the expert keeps
            # tracking it until the avatar has settled. Handing the avatar back
            # to locomotion while it is still moving is what topples it.
            expert = self.experts[self.active]
            self.raw.external_ctrl[0].copy_(expert.target(q, v, 0.0, hold=True))
            self.raw.external_weight.fill_(1.0)
            if self.phase_step >= self.hold_frames - 1:
                self.mode, self.phase_step = "return", -1
                self.events.append(
                    {
                        "event": "skill_motion_end",
                        "skill": self.active,
                        "step": self.total_steps,
                    }
                )
        elif self.mode == "return":
            if self.phase_step == 0:
                self._calm_reference()
            # The run chain hands back from a moving state, so it needs the long
            # fade; the 15-frame fade drops the avatar mid-blend.
            fade = self.run_fade if self.active in self.chain_names else self.return_fade
            if self.active == "run" and self.wind_down:
                # Advance the sprint reference at half speed while the weight
                # fades, so the avatar decelerates before locomotion takes over
                # instead of being handed back at 4 m/s.
                expert = self.experts["run"]
                self.raw.external_ctrl[0].copy_(
                    expert.target(
                        q,
                        v,
                        0.0,
                        advance=(self.phase_step % self.wind_down_divisor == 0),
                    )
                )
            self.raw.external_weight.fill_(max(0.0, 1 - (self.phase_step + 1) / fade))
            if self.phase_step >= fade - 1:
                self.events.append(
                    {
                        "event": "locomotion_return",
                        "skill": self.active,
                        "step": self.total_steps,
                    }
                )
                self.settle_remaining = self.settle_steps
                self.mode, self.active, self.phase_step = "walk", None, -1
        elif self.mode == "spawn_blend":
            self._spawn_blend_step()
            self.raw.external_weight.zero_()
            if self.phase_step >= self.spawn_blend_frames - 1:
                q, v = self._state()
                expert = self.experts[self.active]
                expert.start(q)
                self.source_ctrl = wp.to_torch(self.raw.mjw_data.ctrl)[0].clone()
                self.launch_states[self.active] = expert.alignment.convert(q, v)
                self.mode, self.phase_step = "execute", -1
        elif self.mode == "recover":
            self._recover_step()
            self.raw.external_weight.zero_()
            if self.phase_step >= self.recover_frames - 1:
                self.mode, self.phase_step = "walk", -1
                self.settle_remaining = 0
                self.events.append({"event": "recover_done", "step": self.total_steps})
        else:
            self.raw.external_weight.zero_()
        self.obs, _, terminated, truncated, _ = self.env.step(self.action)
        if bool(terminated.any() or truncated.any()):
            raise RuntimeError("Unexpected automatic physics reset during skill control")
        self.phase_step += 1
        self.total_steps += 1
        return self._state()

    def close(self):
        for expert in self.experts.values():
            expert.close()
        self.env.close()
