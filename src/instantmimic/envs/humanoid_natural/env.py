"""A learned residual controller around a command-warped walking reference."""

import mujoco
import numpy as np
import torch
import warp as wp

from instantmimic.envs.humanoid_wasd.env import HumanoidWasdEnv

from . import kernels as k


class NaturalHumanoidEnv(HumanoidWasdEnv):
    extra_observation_dim = 31
    boundary_reads_constraints = False

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        with np.load(cfg.reference_path) as asset:

            def tensor(name):
                return torch.as_tensor(
                    asset[name].copy(), dtype=torch.float32, device=self.device
                ).contiguous()

            self.reference_walk = tensor("controls")
            self.reference_march = tensor("march_controls")
            self.reference_walk_feet = tensor("foot_height")
            self.reference_march_feet = tensor("march_foot_height")
            self.reference_walk_height = tensor("qpos")[:, 2].contiguous()
            self.reference_march_height = tensor("march_qpos")[:, 2].contiguous()
            self.reference_speed = float(asset["speed"])
        self.reference_state = torch.zeros((self.num_envs, 5), device=self.device)
        self.reference_target = self.default_ctrl.unsqueeze(0).repeat(self.num_envs, 1)
        self.reference_feet = torch.zeros((self.num_envs, 2), device=self.device)
        self.reference_height = torch.zeros(self.num_envs, device=self.device)
        self.previous_feet = torch.zeros((self.num_envs, 2, 3), device=self.device)
        ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, side + "_foot")
            for side in ("right", "left")
        ]
        self.foot_ids = torch.tensor(ids, dtype=torch.int32, device=self.device)
        self.idle_height = float(self.default_q[2].item())

    def _reference(self, advance):
        wp.launch(
            k.reference_kernel,
            self.num_envs,
            inputs=[
                self._cmd_wp,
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

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self._reference(True)

    def _apply_action(self):
        wp.launch(
            k.action_kernel,
            (self.num_envs, self.model.nu),
            inputs=[
                self._actions_wp,
                wp.from_torch(self.reference_target),
                self.mjw_data.ctrl,
                float(self.cfg.action_scale),
            ],
        )

    def _get_observations(self):
        super()._get_observations()
        wp.launch(
            k.observation_kernel,
            self.num_envs,
            inputs=[
                wp.from_torch(self.reference_state),
                wp.from_torch(self.reference_target),
                len(self.reference_walk),
                wp.from_torch(self.obs_buf["policy"]),
            ],
        )
        return self.obs_buf

    def _get_rewards(self):
        wp.launch(
            k.reward_kernel,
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
                int(self.allow_fallen),
                wp.from_torch(self.reward_buf),
            ],
        )
        return self.reward_buf

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        wp.launch(
            k.reset_phase_kernel,
            self.num_envs,
            inputs=[wp.from_torch(reset_mask), wp.from_torch(self.reference_state)],
        )
        self._reference(False)

    def _post_finalize_reset_state(self, reset_mask):
        wp.launch(
            k.reset_feet_kernel,
            (self.num_envs, 2),
            inputs=[
                wp.from_torch(reset_mask),
                self.mjw_data.geom_xpos,
                wp.from_torch(self.foot_ids),
                wp.from_torch(self.previous_feet, dtype=wp.vec3),
            ],
        )
