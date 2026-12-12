"""Long traversal training with physical joint-space velocity feedback."""

import warp as wp

from .extreme_v2 import ExtremeSlopeLeaperEnv
from .terrain_kernels import heading


@wp.kernel(enable_backward=False)
def commands(
    command: wp.array2d(dtype=float),
    manual: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int),
    state: wp.array2d(dtype=float),
    seed: int,
):
    e = wp.tid()
    if manual[e, 0] > 0.5:
        for j in range(3):
            command[e, j] = manual[e, j + 1]
    elif steps[e] % wp.int64(180 + (e % 3) * 30) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, counter[0])
        mode = wp.randf(rng)
        for j in range(3):
            command[e, j] = 0.0
        if mode > 0.12:
            command[e, 0] = wp.where(wp.randf(rng) > 0.45, 9.0, 3.0)
            if mode > 0.94:
                command[e, 0] = -3.0
            if wp.randf(rng) > 0.65:
                command[e, 2] = wp.randf(rng, -0.45, 0.45)
        elif mode > 0.08:
            command[e, 2] = wp.randf(rng, -1.0, 1.0)
    for j in range(3):
        rate = wp.where(j == 2, 0.18, 0.30)
        smooth[e, j] += wp.clamp(command[e, j] - smooth[e, j], -rate, rate)


@wp.kernel(enable_backward=False)
def stride(
    smooth: wp.array2d(dtype=float),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
    yaw_gain: float,
    static_idle: int,
):
    e = wp.tid()
    f = heading(q, e)
    vx = f[0] * v[e, 0] + f[1] * v[e, 1]
    vy = -f[1] * v[e, 0] + f[0] * v[e, 1]
    speed = smooth[e, 0]
    gain = 1.05 + 0.25 * wp.clamp((wp.abs(speed) - 3.0) / 6.0, 0.0, 1.0)
    out[e, 0] = speed * gain + wp.clamp(0.4 * (speed - vx), -2.0, 2.0)
    out[e, 1] = smooth[e, 1] + wp.clamp(-0.5 * vy, -1.0, 1.0)
    out[e, 2] = yaw_gain * smooth[e, 2] + wp.clamp(
        0.3 * (smooth[e, 2] - v[e, 5]), -0.4, 0.4
    )
    if (
        static_idle == 1
        and wp.abs(speed) + wp.abs(smooth[e, 1]) + wp.abs(smooth[e, 2]) < 0.03
    ):
        for j in range(3):
            out[e, j] = 0.0


class ExtremeSlopeFeedbackLeaperEnv(ExtremeSlopeLeaperEnv):
    terrain_command_kernel = commands
    curriculum_interval = 1

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.gait_yaw_gain = float(cfg.get("gait_yaw_gain", 1.0))
        self.gait_static_idle = int(cfg.get("gait_static_idle", False))

    def _prepare_gait(self):
        wp.launch(
            stride,
            self.num_envs,
            inputs=[
                self._smooth,
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                self._gait_source,
                self.gait_yaw_gain,
                self.gait_static_idle,
            ],
        )
