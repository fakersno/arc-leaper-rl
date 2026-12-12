"""3/9 m/s command curriculum and a faster, higher-clearance trot."""

import warp as wp

from .terrain_kernels import heading, sample


@wp.kernel(enable_backward=False)
def command_kernel(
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
    elif steps[e] % wp.int64(60 + (e % 3) * 30) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, counter[0])
        mode = wp.randf(rng)
        top = wp.min(3.0 + float(counter[0]) / 24000.0 * 6.0, 9.0)
        command[e, 0] = 0.0
        command[e, 1] = 0.0
        command[e, 2] = 0.0
        if mode > 0.18:
            command[e, 0] = wp.where(wp.randf(rng) > 0.45, top, 3.0)
            if mode > 0.91:
                command[e, 0] = -wp.where(wp.randf(rng) > 0.5, top, 3.0)
            if wp.randf(rng) > 0.5:
                limit = wp.where(wp.abs(command[e, 0]) > 5.0, 0.45, 0.8)
                command[e, 2] = wp.randf(rng, -limit, limit)
        elif mode > 0.10:
            command[e, 2] = wp.randf(rng, -1.2, 1.2)
    for j in range(3):
        rate = wp.where(j == 2, 0.18, 0.30)
        smooth[e, j] += wp.clamp(command[e, j] - smooth[e, j], -rate, rate)


@wp.kernel(enable_backward=False)
def gait_kernel(
    smooth: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    target: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    dt: float,
    transition_start: float,
    transition_span: float,
):
    e = wp.tid()
    speed = wp.abs(smooth[e, 0])
    turn = wp.abs(smooth[e, 2])
    motion = speed + turn
    amp = wp.min(motion * 8.0, 1.0)
    blend = wp.clamp((motion - transition_start) / transition_span, 0.0, 1.0)
    frequency = wp.min(1.1 + 0.28 * speed + 0.4 * turn, 3.65)
    duty = 0.75 - 0.20 * blend
    phase[e] = wp.frac(phase[e] + dt * frequency * amp)
    for leg in range(4):
        angle = wp.float32(0.7853981634)
        offset = wp.float32(0.0)
        if leg == 1:
            angle = -0.7853981634
            offset = 0.5
        elif leg == 2:
            angle = 2.3561944902
            offset = 0.75 - 0.25 * blend
        elif leg == 3:
            angle = -2.3561944902
            offset = 0.25 - 0.25 * blend
        p = wp.frac(phase[e] + offset)
        u = wp.clamp((p - duty) / (1.0 - duty), 0.0, 1.0)
        travel = 0.5 - p / duty
        lift = float(0.0)
        if p > duty:
            travel = -0.5 + u - wp.sin(6.283185307 * u) / 6.283185307
            lift = (0.32 + 0.08 * blend) * wp.sin(3.141592654 * u) * amp
        swing[e, leg] = lift
        fx = 2.06 * wp.cos(angle)
        fy = 2.06 * wp.sin(angle)
        dx = (smooth[e, 0] - smooth[e, 2] * fy) * duty / frequency * travel
        dy = (smooth[e, 1] + smooth[e, 2] * fx) * duty / frequency * travel
        r = 1.60 + dx * wp.cos(angle) + dy * wp.sin(angle)
        t = -dx * wp.sin(angle) + dy * wp.cos(angle)
        z = -1.0 + lift
        reach = wp.sqrt(r * r + t * t)
        length = wp.sqrt(reach * reach + z * z)
        l1 = wp.sqrt(0.9 * 0.9 + 1.05 * 1.05)
        l2 = wp.sqrt(0.7 * 0.7 + 2.05 * 2.05)
        knee = -wp.acos(
            wp.clamp(
                (length * length - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999
            )
        )
        hip = wp.atan2(z, reach) - wp.atan2(l2 * wp.sin(knee), l1 + l2 * wp.cos(knee))
        target[e, leg * 3] = wp.atan2(t, r)
        target[e, leg * 3 + 1] = wp.atan2(1.05, 0.9) - hip
        target[e, leg * 3 + 2] = wp.atan2(-2.05, 0.7) - wp.atan2(1.05, 0.9) - knee


@wp.kernel(enable_backward=False)
def observations(
    q: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    obs: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
):
    e = wp.tid()
    f = heading(q, e)
    obs[e, 0] = q[e, 2] - state[e, 0]
    for j in range(81):
        x = float(j // 9) - 2.0
        y = (float(j % 9) - 4.0) * 0.75
        z = sample(
            h,
            q[e, 0] + f[0] * x - f[1] * y,
            q[e, 1] + f[1] * x + f[0] * y,
            hx,
            hy,
            spacing,
        )
        obs[e, 63 + j] = wp.clamp(z - state[e, 0], -4.0, 4.0)
