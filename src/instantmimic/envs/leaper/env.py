"""Leaper's twelve articulated joints driven by learned residual PD targets."""

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from instantmimic.envs.direct_rl_env import DirectRLEnv, StepOutputs

from . import kernels as k


class LeaperEnv(DirectRLEnv):
    boundary_reads_constraints = False
    observation_dim = 63
    command_kernel = k.command_kernel
    gait_kernel = k.gait_kernel
    reward_kernel = k.reward_kernel

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if (
            self.model.nu != 12
            or cfg.observation_space != self.observation_dim
            or cfg.action_space != 12
        ):
            raise ValueError(
                f"Leaper requires 12 actuators and {self.observation_dim} observations"
            )
        self.qpos = wp.to_torch(self.mjw_data.qpos)
        self.qvel = wp.to_torch(self.mjw_data.qvel)
        self.commands = torch.zeros((self.num_envs, 3), device=self.device)
        self.manual_commands = torch.zeros((self.num_envs, 4), device=self.device)
        self.smooth_commands = torch.zeros_like(self.commands)
        self.previous_actions = torch.zeros_like(self.actions)
        self.targets = torch.zeros_like(self.actions)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.swing = torch.zeros((self.num_envs, 4), device=self.device)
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
        foot_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_foot")
            for n in ("fl", "fr", "rl", "rr")
        ]
        self._foot_ids = wp.from_torch(
            torch.tensor(foot_ids, device=self.device, dtype=torch.int32)
        )
        self._previous_feet = wp.from_torch(
            torch.zeros((self.num_envs, 4, 3), device=self.device), dtype=wp.vec3
        )
        self._cmd = wp.from_torch(self.commands)
        self._manual = wp.from_torch(self.manual_commands)
        self._smooth = wp.from_torch(self.smooth_commands)
        self._actions = wp.from_torch(self.actions)
        self._previous = wp.from_torch(self.previous_actions)
        self._target = wp.from_torch(self.targets)
        self._phase = wp.from_torch(self.phase)
        self._swing = wp.from_torch(self.swing)

    def set_command(self, forward=0.0, yaw=0.0, lateral=0.0):
        self.manual_commands[:, 0] = 1.0
        self.manual_commands[:, 1] = forward
        self.manual_commands[:, 2] = lateral
        self.manual_commands[:, 3] = yaw
        self.commands[:, 0] = forward
        self.commands[:, 1] = lateral
        self.commands[:, 2] = yaw

    def _pre_physics_step(self, actions):
        wp.launch(
            self.command_kernel,
            self.num_envs,
            inputs=[
                self._cmd,
                self._manual,
                self._smooth,
                wp.from_torch(self.episode_length_buf),
                wp.from_torch(self.common_step_counter),
                int(self.cfg.seed),
            ],
        )
        wp.launch(
            self.gait_kernel,
            self.num_envs,
            inputs=[
                self._smooth,
                self._phase,
                self._target,
                self._swing,
                float(self.step_dt),
            ],
        )
        wp.launch(
            k.stage_kernel,
            (self.num_envs, 12),
            inputs=[wp.from_torch(actions), self._actions, self._previous],
        )
        wp.launch(
            k.snapshot_feet,
            (self.num_envs, 4),
            inputs=[self.mjw_data.geom_xpos, self._foot_ids, self._previous_feet],
        )

    def _apply_action(self):
        wp.launch(
            k.apply_kernel,
            (self.num_envs, 12),
            inputs=[
                self._actions,
                self._target,
                self.mjw_data.ctrl,
                float(self.cfg.action_scale),
            ],
        )

    def _get_observations(self):
        wp.launch(
            k.obs_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._actions,
                self._cmd,
                self._phase,
                self._target,
                wp.from_torch(self.obs_buf["policy"]),
            ],
        )
        return self.obs_buf

    def _get_rewards(self):
        wp.launch(
            self.reward_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._actions,
                self._previous,
                self._cmd,
                self._swing,
                self.mjw_data.geom_xpos,
                self._foot_ids,
                self._previous_feet,
                float(self.step_dt),
                wp.from_torch(self.reward_buf),
            ],
        )
        return self.reward_buf

    def _get_dones(self):
        wp.launch(
            k.dones_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                wp.from_torch(self.episode_length_buf),
                int(self.max_episode_length),
                wp.from_torch(self.reset_terminated),
                wp.from_torch(self.reset_time_outs),
            ],
        )
        return self.reset_terminated, self.reset_time_outs

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        mask = wp.from_torch(reset_mask)
        mjw.reset_data(self.mjw_model, self.mjw_data, mask)
        wp.launch(
            k.reset_kernel,
            self.num_envs,
            inputs=[
                mask,
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self.mjw_data.ctrl,
                self._actions,
                self._previous,
                self._smooth,
                self._target,
                self._phase,
                wp.from_torch(self.common_step_counter),
                int(self.cfg.seed),
            ],
        )
