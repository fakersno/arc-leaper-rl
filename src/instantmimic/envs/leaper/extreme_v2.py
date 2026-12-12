"""Slope-aligned joint reference, horizontal speed feedback and stride feedforward."""

import torch
import warp as wp

from . import terrain_kernels as tk
from .extreme_env import ExtremeLeaperEnv
from .kernels import quat


@wp.func
def frame_at(
    h: wp.array2d(dtype=float),
    x: float,
    y: float,
    f: wp.vec3,
    hx: float,
    hy: float,
    spacing: float,
):
    gx = (
        tk.sample(h, x + 1.2, y, hx, hy, spacing)
        - tk.sample(h, x - 1.2, y, hx, hy, spacing)
    ) / 2.4
    gy = (
        tk.sample(h, x, y + 1.2, hx, hy, spacing)
        - tk.sample(h, x, y - 1.2, hx, hy, spacing)
    ) / 2.4
    magnitude = wp.sqrt(gx * gx + gy * gy)
    scale = wp.min(1.0, 0.70 / wp.max(magnitude, 0.0001))
    gx *= scale
    gy *= scale
    normal = wp.normalize(wp.vec3(-gx, -gy, 1.0))
    forward = wp.normalize(wp.vec3(f[0], f[1], gx * f[0] + gy * f[1]))
    side = wp.normalize(wp.cross(normal, forward))
    return wp.mat33(
        forward[0],
        side[0],
        normal[0],
        forward[1],
        side[1],
        normal[1],
        forward[2],
        side[2],
        normal[2],
    )


@wp.kernel(enable_backward=False)
def stride(smooth: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    e = wp.tid()
    gain = 1.05 + 0.25 * wp.clamp((wp.abs(smooth[e, 0]) - 3.0) / 6.0, 0.0, 1.0)
    out[e, 0] = smooth[e, 0] * gain
    out[e, 1] = smooth[e, 1]
    out[e, 2] = smooth[e, 2]


@wp.kernel(enable_backward=False)
def align_reset(
    mask: wp.array(dtype=wp.bool),
    q: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
):
    e = wp.tid()
    if mask[e]:
        f = tk.heading(q, e)
        basis = frame_at(h, q[e, 0], q[e, 1], f, hx, hy, spacing)
        orientation = wp.quat_from_matrix(basis)
        q[e, 3] = orientation[3]
        q[e, 4] = orientation[0]
        q[e, 5] = orientation[1]
        q[e, 6] = orientation[2]
        mean = tk.ground_mean(h, q[e, 0], q[e, 1], f[0], f[1], hx, hy, spacing)
        for leg in range(4):
            angle = wp.float32(0.7853981634)
            if leg == 1:
                angle = -0.7853981634
            elif leg == 2:
                angle = 2.3561944902
            elif leg == 3:
                angle = -2.3561944902
            ca = wp.cos(angle)
            sa = wp.sin(angle)
            px = 2.06 * ca
            py = 2.06 * sa
            wx = q[e, 0] + f[0] * px - f[1] * py
            wy = q[e, 1] + f[1] * px + f[0] * py
            ground = tk.sample(h, wx, wy, hx, hy, spacing)
            local = wp.transpose(basis) * wp.vec3(
                wx - q[e, 0], wy - q[e, 1], ground - mean - 1.12 + 0.16
            )
            rx = local[0] - 0.46 * ca
            ry = local[1] - 0.46 * sa
            sol = tk.ik(rx * ca + ry * sa, -rx * sa + ry * ca, local[2] - 0.1)
            for j in range(3):
                q[e, 7 + leg * 3 + j] = sol[j]
                ctrl[e, leg * 3 + j] = sol[j]
                target[e, leg * 3 + j] = sol[j]


@wp.kernel(enable_backward=False)
def reference(
    q: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
):
    e, leg = wp.tid()
    angle = wp.float32(0.7853981634)
    if leg == 1:
        angle = -0.7853981634
    elif leg == 2:
        angle = 2.3561944902
    elif leg == 3:
        angle = -2.3561944902
    ca = wp.cos(angle)
    sa = wp.sin(angle)
    a = wp.atan2(1.05, 0.9) - target[e, leg * 3 + 1]
    b = wp.atan2(-2.05, 0.7) - target[e, leg * 3 + 1] - target[e, leg * 3 + 2]
    r = wp.sqrt(0.9 * 0.9 + 1.05 * 1.05) * wp.cos(a) + wp.sqrt(
        0.7 * 0.7 + 2.05 * 2.05
    ) * wp.cos(b)
    az = target[e, leg * 3]
    px = 0.46 * ca + r * wp.cos(angle + az)
    py = 0.46 * sa + r * wp.sin(angle + az)
    f = tk.heading(q, e)
    wx = q[e, 0] + f[0] * px - f[1] * py
    wy = q[e, 1] + f[1] * px + f[0] * py
    ground = tk.sample(h, wx, wy, hx, hy, spacing)
    if swing[e, leg] > 0.001:
        dx = f[0] * smooth[e, 0] * 0.18
        dy = f[1] * smooth[e, 0] * 0.18
        ground = wp.max(
            ground,
            wp.max(
                tk.sample(h, wx + dx, wy + dy, hx, hy, spacing),
                tk.sample(h, wx + 0.5 * dx, wy + 0.5 * dy, hx, hy, spacing),
            ),
        )
    clearance = swing[e, leg] * (1.0 + wp.min(state[e, 2], 0.7))
    basis = frame_at(h, q[e, 0], q[e, 1], f, hx, hy, spacing)
    local = wp.transpose(basis) * wp.vec3(
        wx - q[e, 0], wy - q[e, 1], ground - state[e, 0] - 1.12 + 0.16 + clearance
    )
    rx = local[0] - 0.46 * ca
    ry = local[1] - 0.46 * sa
    sol = tk.ik(rx * ca + ry * sa, -rx * sa + ry * ca, local[2] - 0.1)
    for j in range(3):
        target[e, leg * 3 + j] = sol[j]
    swing[e, leg] = clearance


@wp.kernel(enable_backward=False)
def velocity_observation(
    q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), obs: wp.array2d(dtype=float)
):
    e = wp.tid()
    f = tk.heading(q, e)
    obs[e, 1] = f[0] * v[e, 0] + f[1] * v[e, 1]
    obs[e, 2] = -f[1] * v[e, 0] + f[0] * v[e, 1]
    obs[e, 3] = v[e, 2]


@wp.kernel(enable_backward=False)
def reward_adjust(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    reward: wp.array(dtype=float),
):
    e = wp.tid()
    f = tk.heading(q, e)
    local = wp.quat_rotate_inv(quat(q, e), wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    bx = local[0] - cmd[e, 0]
    by = local[1] - cmd[e, 1]
    vx = f[0] * v[e, 0] + f[1] * v[e, 1] - cmd[e, 0]
    vy = -f[1] * v[e, 0] + f[0] * v[e, 1] - cmd[e, 1]
    correction = 3.0 * (
        wp.exp(-2.0 * (vx * vx + vy * vy)) - wp.exp(-2.0 * (bx * bx + by * by))
    )
    correction += 2.0 * (
        (wp.abs(bx) - wp.abs(vx)) / 3.0 + (wp.abs(by) - wp.abs(vy)) / 1.5
    )
    basis = frame_at(h, q[e, 0], q[e, 1], f, hx, hy, spacing)
    normal = wp.vec3(basis[0, 2], basis[1, 2], basis[2, 2])
    up = wp.quat_rotate(quat(q, e), wp.vec3(0.0, 0.0, 1.0))
    if reward[e] > -9.0:
        reward[e] += correction + 3.0 * (wp.dot(up, normal) - up[2])


class ExtremeSlopeLeaperEnv(ExtremeLeaperEnv):
    curriculum_interval = 6000
    terrain_reference_kernel = reference

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._gait_source = wp.from_torch(torch.zeros_like(self.smooth_commands))

    def _prepare_gait(self):
        wp.launch(stride, self.num_envs, inputs=[self._smooth, self._gait_source])

    def _get_observations(self):
        result = super()._get_observations()
        wp.launch(
            velocity_observation,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                wp.from_torch(result["policy"]),
            ],
        )
        return result

    def _get_rewards(self):
        reward = super()._get_rewards()
        wp.launch(
            reward_adjust,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._cmd,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
                wp.from_torch(reward),
            ],
        )
        return reward

    def _reset_idx(self, mask):
        super()._reset_idx(mask)
        wp.launch(
            align_reset,
            self.num_envs,
            inputs=[
                wp.from_torch(mask),
                self.mjw_data.qpos,
                self.mjw_data.ctrl,
                self._target,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
            ],
        )
