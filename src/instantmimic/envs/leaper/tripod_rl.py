"""Unassisted 9-joint GPU MuJoCo Warp RL environment for three-leg locomotion."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import torch
import warp as wp

from instantmimic.envs.direct_rl_env import DirectRLEnv, StepOutputs

from .mechanical import servo_reset, servo_step
from .terrain_kernels import heading, quat


def build_tripod_mjcf(source_xml: Path, out_xml: Path, missing: str = "fl") -> Path:
    """Create a 9-joint MJCF by removing one leg body subtree and its 3 actuators."""
    root = ET.parse(source_xml).getroot()
    core = root.find(".//body[@name='core']")
    if core is None:
        raise ValueError(f"Missing core body in {source_xml}")
    hip = core.find(f"body[@name='{missing}_hip']")
    if hip is None:
        raise ValueError(f"Missing {missing}_hip in {source_xml}")
    core.remove(hip)
    motors = root.find("actuator")
    if motors is not None:
        for motor in list(motors):
            if (motor.get("joint") or "").startswith(f"{missing}_"):
                motors.remove(motor)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out_xml


@wp.kernel(enable_backward=False)
def tripod_commands_kernel(
    cmd: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int),
    seed: int,
    cmd_interval: int,
    turn_cmd_max: float,
    turn_prob: float,
):
    e = wp.tid()
    if steps[e] % wp.int64(cmd_interval) == wp.int64(0):
        rng = wp.rand_init(seed + 503 * e, counter[0])
        mode = wp.randf(rng)
        fwd = wp.where(mode < 0.2, 0.0, wp.where(mode < 0.85, wp.randf(rng, 0.6, 1.3), -0.7))
        turn = wp.where(
            wp.randf(rng) < turn_prob, 0.0, wp.randf(rng, -turn_cmd_max, turn_cmd_max)
        )
        cmd[e, 0] = fwd
        cmd[e, 1] = 0.0
        cmd[e, 2] = turn


@wp.kernel(enable_backward=False)
def tripod_obs_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    prev_actions: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    obs: wp.array2d(dtype=float),
):
    e = wp.tid()
    q = quat(qpos, e)
    inv_q = wp.quat_inverse(q)
    up = wp.quat_rotate(inv_q, wp.vec3(0.0, 0.0, 1.0))
    f = heading(qpos, e)
    fwd_vel = f[0] * qvel[e, 0] + f[1] * qvel[e, 1]
    lat_vel = f[0] * qvel[e, 1] - f[1] * qvel[e, 0]
    ang_local = wp.quat_rotate(inv_q, wp.vec3(qvel[e, 3], qvel[e, 4], qvel[e, 5]))

    obs[e, 0] = qpos[e, 2]
    obs[e, 1] = up[0]
    obs[e, 2] = up[1]
    obs[e, 3] = up[2]
    obs[e, 4] = fwd_vel
    obs[e, 5] = lat_vel
    obs[e, 6] = qvel[e, 2]
    obs[e, 7] = ang_local[0]
    obs[e, 8] = ang_local[1]
    obs[e, 9] = ang_local[2]
    for j in range(9):
        obs[e, 10 + j] = qpos[e, 7 + j]
        obs[e, 19 + j] = 0.1 * qvel[e, 6 + j]
        obs[e, 28 + j] = prev_actions[e, j]
    obs[e, 37] = cmd[e, 0]
    obs[e, 38] = cmd[e, 1]
    obs[e, 39] = cmd[e, 2]


@wp.kernel(enable_backward=False)
def tripod_apply_kernel(
    actions: wp.array2d(dtype=float),
    neutral: wp.array(dtype=float),
    desired: wp.array2d(dtype=float),
    action_scale: float,
):
    e, j = wp.tid()
    desired[e, j] = neutral[j] + action_scale * actions[e, j]


@wp.kernel(enable_backward=False)
def tripod_reward_done_kernel(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    prev_actions: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    rewards: wp.array(dtype=float),
    terminated: wp.array(dtype=wp.bool),
    fwd_track_weight: float,
    yaw_track_weight: float,
    joint_track_weight: float,
    fwd_lin_penalty: float,
    yaw_lin_penalty: float,
):
    e = wp.tid()
    up = wp.quat_rotate(quat(qpos, e), wp.vec3(0.0, 0.0, 1.0))
    if up[2] < 0.45 or qpos[e, 2] < 0.52:
        terminated[e] = True
        rewards[e] = -10.0
        return
    terminated[e] = False
    f = heading(qpos, e)
    fwd = f[0] * qvel[e, 0] + f[1] * qvel[e, 1]
    lat = f[0] * qvel[e, 1] - f[1] * qvel[e, 0]
    dv = fwd - cmd[e, 0]
    dw = qvel[e, 5] - cmd[e, 2]
    fwd_track = wp.exp(-1.5 * dv * dv)
    yaw_track = wp.exp(-2.5 * dw * dw)
    r = (
        0.5
        + fwd_track_weight * fwd_track
        + yaw_track_weight * yaw_track
        + joint_track_weight * fwd_track * yaw_track
        + 0.8 * up[2]
        - fwd_lin_penalty * wp.min(wp.abs(dv), 2.0)
        - yaw_lin_penalty * wp.min(wp.abs(dw), 2.0)
        - 0.25 * wp.min(lat * lat, 4.0)
        - 0.12 * wp.min(qvel[e, 3] * qvel[e, 3] + qvel[e, 4] * qvel[e, 4], 4.0)
        - 0.08 * wp.min(qvel[e, 2] * qvel[e, 2], 4.0)
    )
    smooth_cost = float(0.0)
    for j in range(9):
        da = actions[e, j] - prev_actions[e, j]
        smooth_cost += 0.025 * da * da + 0.0005 * qvel[e, 6 + j] * qvel[e, 6 + j]
    rewards[e] = r - wp.min(smooth_cost, 1.5)


@wp.kernel(enable_backward=False)
def tripod_reset_kernel(
    mask: wp.array(dtype=wp.bool),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    neutral: wp.array(dtype=float),
    actions: wp.array2d(dtype=float),
    prev_actions: wp.array2d(dtype=float),
    counter: wp.array(dtype=int),
    seed: int,
):
    e = wp.tid()
    if mask[e]:
        rng = wp.rand_init(seed + 71 * e, counter[0])
        qpos[e, 0] = 0.0
        qpos[e, 1] = 0.0
        qpos[e, 2] = 1.18
        qpos[e, 3] = 1.0
        qpos[e, 4] = 0.0
        qpos[e, 5] = 0.0
        qpos[e, 6] = 0.0
        for k in range(6):
            qvel[e, k] = 0.0
        for j in range(9):
            qpos[e, 7 + j] = neutral[j] + wp.randf(rng, -0.05, 0.05)
            qvel[e, 6 + j] = 0.0
            actions[e, j] = 0.0
            prev_actions[e, j] = 0.0


class TripodRLEnv(DirectRLEnv):
    """Unassisted 9-joint three-leg locomotion trained with zero external root wrenches."""

    observation_dim = 40

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if (
            self.model.nu != 9
            or cfg.observation_space != self.observation_dim
            or cfg.action_space != 9
        ):
            raise ValueError(
                f"TripodRLEnv requires 9 actuators, 9 actions, and {self.observation_dim} obs"
            )
        self.qpos = wp.to_torch(self.mjw_data.qpos)
        self.qvel = wp.to_torch(self.mjw_data.qvel)
        self.commands = torch.zeros((self.num_envs, 3), device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.servo_pos = torch.zeros_like(self.actions)
        self.servo_vel = torch.zeros_like(self.actions)
        self.servo_desired = torch.zeros_like(self.actions)

        # Standing tripod pose repeated across the 3 remaining legs: [yaw=0, hip, knee]
        neutral = torch.tensor(
            [0.0, 0.25, -1.05] * 3, dtype=torch.float32, device=self.device
        )
        self._neutral = wp.from_torch(neutral)
        self._neutral_batch = wp.from_torch(neutral.unsqueeze(0).expand(self.num_envs, 9).contiguous())
        self._cmd = wp.from_torch(self.commands)
        self._actions = wp.from_torch(self.actions)
        self._prev_actions = wp.from_torch(self.previous_actions)
        self._servo_pos = wp.from_torch(self.servo_pos)
        self._servo_vel = wp.from_torch(self.servo_vel)
        self._servo_desired = wp.from_torch(self.servo_desired)
        self.obs_buf = {
            "policy": torch.zeros(
                (self.num_envs, self.observation_dim), device=self.device
            )
        }
        self._default_step_outputs = StepOutputs(
            observations=self.obs_buf,
            rewards=self._default_reward_buf,
            terminated=self._default_terminated_buf,
            truncated=self._default_truncated_buf,
        )
        self.servo_lag = float(cfg.get("servo_lag", 0.022))
        self.servo_mass_ratio = float(cfg.get("servo_mass_ratio", 1.0))
        self.servo_max_vel = float(cfg.get("servo_max_vel", 60.0))
        self.servo_max_acc = float(cfg.get("servo_max_acc", 650.0))
        self.random_commands = bool(cfg.get("random_commands", True))
        self.cmd_interval = int(cfg.get("cmd_interval", 75))
        self.turn_cmd_max = float(cfg.get("turn_cmd_max", 0.5))
        self.turn_prob = float(cfg.get("turn_prob", 0.45))
        self.fwd_track_weight = float(cfg.get("fwd_track_weight", 2.2))
        self.yaw_track_weight = float(cfg.get("yaw_track_weight", 1.4))
        self.joint_track_weight = float(cfg.get("joint_track_weight", 0.0))
        self.fwd_lin_penalty = float(cfg.get("fwd_lin_penalty", 0.0))
        self.yaw_lin_penalty = float(cfg.get("yaw_lin_penalty", 0.0))

    def _pre_physics_step(self, actions):
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-1.5, 1.5))
        # Enforce zero external force/torque on the root body.
        wp.to_torch(self.mjw_data.qfrc_applied).zero_()
        if self.random_commands:
            wp.launch(
                tripod_commands_kernel,
                self.num_envs,
                inputs=[
                    self._cmd,
                    wp.from_torch(self.episode_length_buf),
                    wp.from_torch(self.common_step_counter),
                    int(self.cfg.seed),
                    self.cmd_interval,
                    self.turn_cmd_max,
                    self.turn_prob,
                ],
            )

    def _apply_action(self):
        wp.launch(
            tripod_apply_kernel,
            (self.num_envs, 9),
            inputs=[
                self._actions,
                self._neutral,
                self._servo_desired,
                float(self.cfg.action_scale),
            ],
        )
        wp.launch(
            servo_step,
            (self.num_envs, 9),
            inputs=[
                self._servo_desired,
                self._servo_pos,
                self._servo_vel,
                self.mjw_data.ctrl,
                self.servo_lag,
                self.servo_mass_ratio,
                self.servo_max_vel,
                self.servo_max_acc,
                float(self.physics_dt),
            ],
        )

    def _get_observations(self):
        wp.launch(
            tripod_obs_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._prev_actions,
                self._cmd,
                wp.from_torch(self.obs_buf["policy"]),
            ],
        )
        return self.obs_buf

    def _get_rewards(self):
        wp.launch(
            tripod_reward_done_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._actions,
                self._prev_actions,
                self._cmd,
                wp.from_torch(self.reward_buf),
                wp.from_torch(self.reset_terminated),
                self.fwd_track_weight,
                self.yaw_track_weight,
                self.joint_track_weight,
                self.fwd_lin_penalty,
                self.yaw_lin_penalty,
            ],
        )
        return self.reward_buf

    def _get_dones(self):
        truncated = self.episode_length_buf >= self.max_episode_length
        return self.reset_terminated, truncated

    def _reset_idx(self, reset_mask):
        wp.launch(
            tripod_reset_kernel,
            self.num_envs,
            inputs=[
                wp.from_torch(reset_mask),
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._neutral,
                self._actions,
                self._prev_actions,
                wp.from_torch(self.common_step_counter),
                int(self.cfg.seed),
            ],
        )
        wp.launch(
            servo_reset,
            (self.num_envs, 9),
            inputs=[
                wp.from_torch(reset_mask),
                self._neutral_batch,
                self._servo_pos,
                self._servo_vel,
            ],
        )
        wp.to_torch(self.mjw_data.qfrc_applied)[reset_mask] = 0.0
        self.episode_length_buf[reset_mask] = 0
