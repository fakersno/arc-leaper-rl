"""Direct PD humanoid with velocity/yaw rewards and no motion demonstration."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from instantmimic.envs.config_access import get_block, get_value
from instantmimic.envs.direct_rl_env import DirectRLEnv, StepOutputs

from . import kernels as k


class HumanoidWasdEnv(DirectRLEnv):
    boundary_reads_constraints = False
    extra_observation_dim = 0

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self.qpos = wp.to_torch(self.mjw_data.qpos)
        self.qvel = wp.to_torch(self.mjw_data.qvel)
        self.commands = torch.zeros((self.num_envs, 3), device=self.device)
        self.manual_commands = torch.zeros((self.num_envs, 4), device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        default = np.zeros(self.model.nu, dtype=np.float64)
        posture = {
            "right_shoulder_x": 1.3,
            "left_shoulder_x": -1.3,
            "right_elbow": 0.2,
            "left_elbow": -0.2,
            "right_hip_y": -0.08,
            "left_hip_y": -0.08,
            "right_knee": 0.16,
            "left_knee": 0.16,
            "right_ankle_y": -0.08,
            "left_ankle_y": -0.08,
        }
        velocity = np.zeros(self.model.nv)
        for a in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            default[a] = posture.get(name, 0.0)
            j = self.model.actuator_trnid[a, 0]
            adr = self.model.jnt_dofadr[j]
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                velocity[adr : adr + 3] += default[a] * self.model.actuator_gear[a, :3]
            else:
                velocity[adr] = default[a]
        q = self.model.qpos0.copy()
        mujoco.mj_integratePos(self.model, q, velocity, 1.0)
        q[2] = 0.9
        # Place the actual sole on the floor, independent of the standing pose.
        data = mujoco.MjData(self.model)
        data.qpos[:] = q
        mujoco.mj_forward(self.model, data)
        feet = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("right_foot", "left_foot")
        ]
        bottom = min(data.geom_xpos[g, 2] - self.model.geom_size[g, 2] for g in feet)
        q[2] += 0.005 - bottom
        self.default_q = torch.tensor(q, device=self.device, dtype=torch.float32)
        self.default_ctrl = torch.tensor(
            default, device=self.device, dtype=torch.float32
        )
        width = (
            13
            + self.model.nq
            - 7
            + self.model.nv
            - 6
            + self.model.nu
            + self.extra_observation_dim
        )
        if cfg.observation_space != width or cfg.action_space != self.model.nu:
            raise ValueError(f"WASD spaces must be obs={width}, action={self.model.nu}")
        self.obs_buf = {
            "policy": torch.zeros((self.num_envs, width), device=self.device)
        }
        self._default_step_outputs = StepOutputs(
            observations=self.obs_buf,
            rewards=self._default_reward_buf,
            terminated=self._default_terminated_buf,
            truncated=self._default_truncated_buf,
        )
        self._cmd_wp = wp.from_torch(self.commands)
        self._manual_wp = wp.from_torch(self.manual_commands)
        self._actions_wp = wp.from_torch(self.actions)
        self._previous_wp = wp.from_torch(self.previous_actions)
        self._default_q_wp = wp.from_torch(self.default_q)
        self._default_ctrl_wp = wp.from_torch(self.default_ctrl)
        reset_block = get_block(cfg, "reset", required=False) or {}
        self.pose_noise_std = float(get_value(reset_block, "pose_noise_std", 0.0))
        self.joint_vel_noise_std = float(
            get_value(reset_block, "joint_velocity_noise_std", 0.0)
        )
        self.root_pos_noise_std = float(
            get_value(reset_block, "root_position_noise_std", 0.0)
        )
        self.root_yaw_noise_std = float(
            get_value(reset_block, "root_yaw_noise_std", 0.0)
        )
        self.root_vel_noise_std = float(
            get_value(reset_block, "root_velocity_noise_std", 0.0)
        )
        self.fallen_start_prob = float(
            get_value(reset_block, "fallen_start_prob", 0.0)
        )
        self.handback_prob = float(get_value(reset_block, "handback_prob", 0.0))
        self.handback_count = 0
        self._handback_qpos = wp.from_torch(
            torch.zeros((1, int(self.mjw_data.qpos.shape[1])), device=self.device)
        )
        self._handback_qvel = wp.from_torch(
            torch.zeros((1, int(self.mjw_data.qvel.shape[1])), device=self.device)
        )
        handback_path = get_value(reset_block, "handback_states_path", None)
        if handback_path:
            payload = np.load(handback_path)
            qpos = np.ascontiguousarray(payload["qpos"], dtype=np.float32)
            qvel = np.ascontiguousarray(payload["qvel"], dtype=np.float32)
            self._handback_qpos = wp.from_torch(
                torch.as_tensor(qpos, device=self.device)
            )
            self._handback_qvel = wp.from_torch(
                torch.as_tensor(qvel, device=self.device)
            )
            self.handback_count = int(qpos.shape[0])

        # Terrain training: sample the start position over the whole course and
        # lift the root onto the terrain there.
        self.terrain_prob = float(get_value(reset_block, "terrain_prob", 0.0))
        self.terrain_nx = 0
        self.terrain_ny = 0
        self.terrain_tile = 1.0
        self.terrain_origin_x = 0.0
        self.terrain_origin_y = 0.0
        self._terrain_heights = wp.from_torch(
            torch.zeros((1, 1), device=self.device)
        )
        terrain_path = get_value(reset_block, "terrain_heights_path", None)
        if terrain_path:
            payload = np.load(terrain_path)
            heights = np.ascontiguousarray(payload["heights"], dtype=np.float32)
            self._terrain_heights = wp.from_torch(
                torch.as_tensor(heights, device=self.device)
            )
            self.terrain_nx = int(heights.shape[0])
            self.terrain_ny = int(heights.shape[1])
            self.terrain_tile = float(payload["tile"])
            self.terrain_origin_x = float(payload["origin_x"])
            self.terrain_origin_y = float(payload["origin_y"])
        termination_block = get_block(cfg, "termination", required=False) or {}
        self.allow_fallen = int(
            bool(get_value(termination_block, "allow_fallen", False))
        )
        self._reset_seed = torch.tensor(
            [0 if cfg.seed is None else int(cfg.seed)],
            device=self.device,
            dtype=torch.int32,
        )

    def set_command(self, forward=0.0, yaw=0.0, lateral=0.0):
        """Live command tensor; writes survive CUDA graph replay."""
        self.manual_commands[:, 0] = 1.0
        self.manual_commands[:, 1] = forward
        self.manual_commands[:, 2] = lateral
        self.manual_commands[:, 3] = yaw
        self.commands[:, 0] = forward
        self.commands[:, 1] = lateral
        self.commands[:, 2] = yaw

    def _update_commands(self):
        wp.launch(
            k.commands_kernel,
            self.num_envs,
            inputs=[
                self._cmd_wp,
                self._manual_wp,
                wp.from_torch(self.episode_length_buf),
                wp.from_torch(self.common_step_counter),
                int(self.cfg.seed),
                90,
            ],
        )

    def _pre_physics_step(self, actions):
        self._update_commands()
        wp.launch(
            k.stage_kernel,
            (self.num_envs, self.model.nu),
            inputs=[
                wp.from_torch(actions),
                self._actions_wp,
                self._previous_wp,
            ],
        )

    def _apply_action(self):
        wp.launch(
            k.apply_kernel,
            (self.num_envs, self.model.nu),
            inputs=[
                self._actions_wp,
                self._default_ctrl_wp,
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
                self._actions_wp,
                self._cmd_wp,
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
                self._actions_wp,
                self._previous_wp,
                self._cmd_wp,
                int(self.allow_fallen),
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
                int(self.allow_fallen),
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
                self._default_q_wp,
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self.mjw_data.ctrl,
                self._default_ctrl_wp,
                self._actions_wp,
                self._previous_wp,
                self._reset_seed,
                self.common_step_counter,
                float(self.pose_noise_std),
                float(self.joint_vel_noise_std),
                float(self.root_pos_noise_std),
                float(self.root_yaw_noise_std),
                float(self.root_vel_noise_std),
                float(self.fallen_start_prob),
                self._handback_qpos,
                self._handback_qvel,
                int(self.handback_count),
                float(self.handback_prob),
                self._terrain_heights,
                int(self.terrain_nx),
                int(self.terrain_ny),
                float(self.terrain_tile),
                float(self.terrain_origin_x),
                float(self.terrain_origin_y),
                float(self.terrain_prob),
            ],
        )
        self._update_commands()
