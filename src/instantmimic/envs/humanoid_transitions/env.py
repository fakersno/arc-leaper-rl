"""Fine-tune the natural gait on frequent, structured control transitions."""

import torch
import warp as wp

from instantmimic.envs.humanoid_natural.env import NaturalHumanoidEnv

from . import kernels as k


class TransitionHumanoidEnv(NaturalHumanoidEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self.filtered_commands = torch.zeros_like(self.commands)
        self.motion_history = torch.zeros((self.num_envs, 3), device=self.device)

    def _update_commands(self):
        wp.launch(
            k.commands_kernel,
            self.num_envs,
            inputs=[
                self._cmd_wp,
                self._manual_wp,
                wp.from_torch(self.episode_length_buf),
                int(self.cfg.seed),
                float(self.step_dt),
            ],
        )

    def _reference(self, advance):
        wp.launch(
            k.reference_kernel,
            self.num_envs,
            inputs=[
                self._cmd_wp,
                wp.from_torch(self.filtered_commands),
                wp.from_torch(self.reference_state),
                self._default_ctrl_wp,
                wp.from_torch(self.reference_walk),
                wp.from_torch(self.reference_march),
                wp.from_torch(self.reference_walk_feet),
                wp.from_torch(self.reference_march_feet),
                wp.from_torch(self.reference_walk_height),
                wp.from_torch(self.reference_march_height),
                self.reference_speed,
                self.idle_height,
                float(self.step_dt),
                int(advance),
                wp.from_torch(self.reference_target),
                wp.from_torch(self.reference_feet),
                wp.from_torch(self.reference_height),
            ],
        )

    def _get_rewards(self):
        wp.launch(
            k.gait_reward_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self.mjw_data.actuator_length,
                wp.from_torch(self.reference_target),
                wp.from_torch(self.reference_feet),
                wp.from_torch(self.reference_height),
                self.mjw_data.geom_xpos,
                self.mjw_data.geom_xmat,
                wp.from_torch(self.foot_ids),
                wp.from_torch(self.previous_feet, dtype=wp.vec3),
                self._actions_wp,
                self._previous_wp,
                self._cmd_wp,
                float(self.step_dt),
                float(self.cfg.get("stance_slip_scale", 0.7)),
                wp.from_torch(self.reward_buf),
            ],
        )
        wp.launch(
            k.transition_reward_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._cmd_wp,
                wp.from_torch(self.motion_history),
                float(self.step_dt),
                float(self.cfg.get("yaw_acceleration_scale", 0.001)),
                wp.from_torch(self.reward_buf),
            ],
        )
        return self.reward_buf

    def _reset_idx(self, reset_mask):
        wp.launch(
            k.reset_transition_kernel,
            self.num_envs,
            inputs=[
                wp.from_torch(reset_mask),
                wp.from_torch(self.filtered_commands),
                wp.from_torch(self.motion_history),
            ],
        )
        super()._reset_idx(reset_mask)
