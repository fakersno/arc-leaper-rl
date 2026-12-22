"""Per-leg support history for training. This never writes motor commands."""

import mujoco_warp as mjw
import torch
import warp as wp

from .terrain_kernels import heading


@wp.kernel(enable_backward=False)
def drive_reward(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    weight: float,
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    if rewards[e] > -9.0:
        f = heading(q, e)
        speed = f[0] * v[e, 0] + f[1] * v[e, 1]
        # Dense gradient even far from sprint speed, with no benefit to overshoot.
        gain = wp.abs(cmd[e, 0]) - wp.abs(cmd[e, 0] - speed)
        rewards[e] += weight * wp.clamp(gain, -1.5, 5.4)


@wp.kernel(enable_backward=False)
def collect_load(
    count: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    world: wp.array(dtype=int),
    forces: wp.array(dtype=wp.spatial_vector),
    feet: wp.array(dtype=int),
    load: wp.array2d(dtype=float),
):
    i = wp.tid()
    if i < count[0]:
        pair = pairs[i]
        for j in range(4):
            if feet[j] == pair[0] or feet[j] == pair[1]:
                wp.atomic_add(load, world[i], j, wp.max(0.0, forces[i][0]))


@wp.kernel(enable_backward=False)
def support_history(
    load: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    dt: float,
    weight: float,
    age: wp.array2d(dtype=float),
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    moving = wp.abs(command[e, 0]) + wp.abs(command[e, 2]) > 0.15
    score = float(0.0)
    for j in range(4):
        # A foot hovering just above the ground or brushing it cannot reset the clock.
        loaded = load[e, j] > 8.0
        t = age[e, j]
        if loaded:
            if not moving or swing[e, j] < 0.035:
                score += 0.26
            if moving and t >= 0.09 and t <= 0.36:
                score += 0.45
            age[e, j] = 0.0
        else:
            age[e, j] = t + dt
            if moving and swing[e, j] > 0.08 and t < 0.26:
                score += 0.18
            score -= wp.clamp((t - 0.26) * 6.0, 0.0, 1.5)
    if rewards[e] > -9.0:
        rewards[e] += weight * score


class FootLoadReward:
    def __init__(self, env, weight):
        self.weight = weight
        self.age = torch.zeros_like(env.feet_air_time)
        data = env.mjw_data
        self.load = wp.zeros(self.age.shape, dtype=float, device=data.qpos.device)
        n = data.contact.geom.shape[0]
        self.indices = wp.from_torch(
            torch.arange(n, device=env.device, dtype=torch.int32)
        )
        self.forces = wp.zeros(n, dtype=wp.spatial_vector, device=data.qpos.device)

    def add(self, env, reward):
        data = env.mjw_data
        self.load.zero_()
        mjw.contact_force(env.mjw_model, data, self.indices, False, self.forces)
        wp.launch(
            collect_load,
            self.indices.size,
            inputs=[
                data.nacon,
                data.contact.geom,
                data.contact.worldid,
                self.forces,
                env._foot_ids,
                self.load,
            ],
        )
        wp.launch(
            support_history,
            env.num_envs,
            inputs=[
                self.load,
                env._swing,
                env._cmd,
                float(env.step_dt),
                self.weight,
                wp.from_torch(self.age),
                wp.from_torch(reward),
            ],
        )
        if env.cfg.get("drive_weight", 0.0):
            wp.launch(
                drive_reward,
                env.num_envs,
                inputs=[
                    data.qpos,
                    data.qvel,
                    env._cmd,
                    float(env.cfg.drive_weight),
                    wp.from_torch(reward),
                ],
            )
