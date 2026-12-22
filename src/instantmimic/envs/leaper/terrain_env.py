"""Heightfield-aware Leaper, with 81 heading-aligned terrain observations."""

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from instantmimic.envs.direct_rl_env import DirectRLEnv

from . import kernels as base
from . import run_kernels as run
from . import terrain_kernels as k
from .env import LeaperEnv


@wp.kernel(enable_backward=False)
def _record_leap_substep(
    step: int,
    count: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    forces: wp.array(dtype=wp.spatial_vector),
    feet: wp.array(dtype=int),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    samples: wp.array2d(dtype=float),
):
    i = wp.tid()
    samples[step, i] = q[0, i]
    if i < 18:
        samples[step, 19 + i] = v[0, i]
    if i < 4:
        load = float(0.0)
        for c in range(wp.min(count[0], pairs.shape[0])):
            if pairs[c][0] == feet[i] or pairs[c][1] == feet[i]:
                load += forces[c][0]
        samples[step, 37 + i] = load


@wp.kernel(enable_backward=False)
def _mask_high_jump_dones(
    allow: wp.array(dtype=wp.int32),
    terminated: wp.array(dtype=wp.bool),
):
    e = wp.tid()
    if allow[0] != 0:
        terminated[e] = False


class TerrainLeaperEnv(LeaperEnv):
    observation_dim = 144
    family_count = 8
    patch_size = 24.0
    curriculum_interval = 12000
    terrain_command_kernel = k.command_kernel
    gait_kernel = run.gait_kernel
    gait_parameters = ()
    terrain_observation_kernel = k.observations
    terrain_reference_kernel = k.foot_reference

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if self.model.nhfield != 1:
            raise ValueError("Leaper terrain task requires one heightfield")
        self.half_x = float(self.model.hfield_size[0, 0])
        self.half_y = float(self.model.hfield_size[0, 1])
        nr = int(self.model.hfield_nrow[0])
        nc = int(self.model.hfield_ncol[0])
        self.spacing = 2 * self.half_x / (nc - 1)
        height = self.model.hfield_data.reshape(nr, nc) * self.model.hfield_size[0, 2]
        self.height_grid = height.astype(np.float32)
        self._heights = wp.from_torch(
            torch.as_tensor(
                height, dtype=torch.float32, device=self.device
            ).contiguous()
        )
        self.terrain_state = torch.zeros((self.num_envs, 8), device=self.device)
        self._terrain_state = wp.from_torch(self.terrain_state)
        self.spawn = torch.zeros((self.num_envs, 4), device=self.device)
        self._spawn = wp.from_torch(self.spawn)
        self.atlas_mode = int(self.half_x > 150)
        # Legacy atlas has a 96m half-width; courses are 24m.
        if self.family_count == 8:
            self.atlas_mode = int(self.half_x > 30)
        if self.atlas_mode and self.family_count == 9 and cfg.get("focus_footing", False):
            self.atlas_mode = 2
        self.family = int(cfg.get("terrain_family", 0))
        self._gait_source = self._smooth
        self.clearance_scale = (
            torch.ones(1, device=self.device) if cfg.get("scale_swing", False) else None
        )
        self.allow_high_jump_buf = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._allow_high_jump = wp.from_torch(self.allow_high_jump_buf)
        self.leap_samples = None
        if cfg.get("record_leap", False) and self.num_envs == 1:
            n = self.mjw_data.contact.geom.shape[0]
            self._contact_indices = wp.from_torch(torch.arange(n, device=self.device, dtype=torch.int32))
            self._contact_forces = wp.zeros(n, dtype=wp.spatial_vector, device=self.mjw_data.qpos.device)
            self.leap_samples = torch.zeros((cfg.decimation, 41), device=self.device)
            self._leap_samples = wp.from_torch(self.leap_samples)

    def _post_physics_substep(self, substep_idx):
        if self.leap_samples is None:
            return
        # Read forces before the next position update rebuilds the contact rows.
        d = self.mjw_data
        mjw.contact_force(self.mjw_model, d, self._contact_indices, False, self._contact_forces)
        wp.launch(
            _record_leap_substep, 19,
            inputs=[substep_idx, d.nacon, d.contact.geom, self._contact_forces,
                    self._foot_ids, d.qpos, d.qvel, self._leap_samples],
        )

    @property
    def allow_high_jump(self) -> bool:
        return bool(self.allow_high_jump_buf[0].item())

    @allow_high_jump.setter
    def allow_high_jump(self, value: bool) -> None:
        self.allow_high_jump_buf.fill_(1 if value else 0)

    def _prepare_gait(self):
        pass

    def _can_parallelize_dones_and_rewards(self):
        return False

    def set_spawn(self, x=0.0, y=0.0, yaw=0.0):
        self.spawn[:] = torch.tensor([1.0, x, y, yaw], device=self.device)

    def _ground(self):
        wp.launch(
            k.ground_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self._heights,
                self._terrain_state,
                self.half_x,
                self.half_y,
                self.spacing,
            ],
        )

    def _pre_physics_step(self, actions):
        self._ground()
        wp.launch(
            self.terrain_command_kernel,
            self.num_envs,
            inputs=[
                self._cmd,
                self._manual,
                self._smooth,
                wp.from_torch(self.episode_length_buf),
                wp.from_torch(self.common_step_counter),
                self._terrain_state,
                int(self.cfg.seed),
            ],
        )
        self._prepare_gait()
        wp.launch(
            self.gait_kernel,
            self.num_envs,
            inputs=[
                self._gait_source,
                self._phase,
                self._target,
                self._swing,
                float(self.step_dt),
                *self.gait_parameters,
            ],
        )
        if self.clearance_scale is not None:
            self.swing.mul_(self.clearance_scale)
        wp.launch(
            self.terrain_reference_kernel,
            (self.num_envs, 4),
            inputs=[
                self.mjw_data.qpos,
                self._smooth,
                self._target,
                self._swing,
                self._terrain_state,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
            ],
        )
        wp.launch(
            base.stage_kernel,
            (self.num_envs, 12),
            inputs=[wp.from_torch(actions), self._actions, self._previous],
        )
        wp.launch(
            base.snapshot_feet,
            (self.num_envs, 4),
            inputs=[self.mjw_data.geom_xpos, self._foot_ids, self._previous_feet],
        )

    def _get_observations(self):
        self._ground()
        super()._get_observations()
        wp.launch(
            self.terrain_observation_kernel,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self._heights,
                self._terrain_state,
                wp.from_torch(self.obs_buf["policy"]),
                self.half_x,
                self.half_y,
                self.spacing,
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
                self._actions,
                self._previous,
                self._cmd,
                self._swing,
                self.mjw_data.geom_xpos,
                self._foot_ids,
                self._previous_feet,
                self._terrain_state,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
                float(self.step_dt),
                wp.from_torch(self.reward_buf),
            ],
        )
        return self.reward_buf

    def _get_dones(self):
        self._ground()
        wp.launch(
            k.dones,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self._terrain_state,
                wp.from_torch(self.episode_length_buf),
                int(self.max_episode_length),
                self.half_x,
                self.half_y,
                wp.from_torch(self.reset_terminated),
                wp.from_torch(self.reset_time_outs),
            ],
        )
        wp.launch(
            _mask_high_jump_dones,
            self.num_envs,
            inputs=[self._allow_high_jump, wp.from_torch(self.reset_terminated)],
        )
        return self.reset_terminated, self.reset_time_outs

    def _reset_idx(self, reset_mask):
        DirectRLEnv._reset_idx(self, reset_mask)
        mask = wp.from_torch(reset_mask)
        mjw.reset_data(self.mjw_model, self.mjw_data, mask)
        wp.launch(
            k.reset,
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
                self._terrain_state,
                self._spawn,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
                wp.from_torch(self.common_step_counter),
                int(self.cfg.seed),
                self.atlas_mode,
                self.family,
                self.family_count,
                self.patch_size,
                self.curriculum_interval,
            ],
        )
