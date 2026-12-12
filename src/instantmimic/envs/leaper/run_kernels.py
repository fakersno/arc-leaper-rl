"""Fast command changes and a speed-adaptive crawl-to-trot locomotion prior."""

import warp as wp

from .kernels import quat


@wp.kernel(enable_backward=False)
def command_kernel(
    command: wp.array2d(dtype=float),
    manual: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int),
    seed: int,
):
    e = wp.tid()
    # Different worlds switch every 1, 1.5, 2 or 2.5 seconds.
    period = 30 + (e % 4) * 15
    if manual[e, 0] > 0.5:
        for j in range(3):
            command[e, j] = manual[e, j + 1]
    elif steps[e] % wp.int64(period) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, counter[0])
        mode = wp.randf(rng)
        command[e, 0] = 0.0
        command[e, 1] = 0.0
        command[e, 2] = 0.0
        if mode > 0.25:
            command[e, 0] = wp.randf(rng, 0.35, 4.5)
            if mode > 0.87:
                command[e, 0] = wp.randf(rng, -1.5, -0.35)
            if wp.randf(rng) > 0.35:
                turn_limit = wp.where(wp.abs(command[e, 0]) > 2.5, 0.65, 1.2)
                command[e, 2] = wp.randf(rng, -turn_limit, turn_limit)
        elif mode > 0.13:
            command[e, 2] = wp.randf(rng, -1.3, 1.3)
    for j in range(3):
        rate = wp.where(j == 2, 0.15, 0.20)
        smooth[e, j] += wp.clamp(command[e, j] - smooth[e, j], -rate, rate)


@wp.kernel(enable_backward=False)
def gait_kernel(
    smooth: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    target: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    dt: float,
):
    e = wp.tid()
    speed = wp.abs(smooth[e, 0])
    turn = wp.abs(smooth[e, 2])
    motion = speed + turn
    amp = wp.min(motion * 8.0, 1.0)
    blend = wp.clamp((motion - 0.4) / 1.3, 0.0, 1.0)
    frequency = wp.min(1.05 + 0.40 * speed + 0.50 * turn, 2.65)
    duty = 0.75 - 0.15 * blend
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
        height = float(0.0)
        if p > duty:
            travel = -0.5 + u - wp.sin(6.283185307 * u) / 6.283185307
            height = (0.24 + 0.04 * blend) * wp.sin(3.141592654 * u) * amp
        swing[e, leg] = height
        foot_x = 2.06 * wp.cos(angle)
        foot_y = 2.06 * wp.sin(angle)
        vx = smooth[e, 0] - smooth[e, 2] * foot_y
        vy = smooth[e, 1] + smooth[e, 2] * foot_x
        dx = vx * duty / frequency * travel
        dy = vy * duty / frequency * travel
        radial = 1.60 + dx * wp.cos(angle) + dy * wp.sin(angle)
        tangent = -dx * wp.sin(angle) + dy * wp.cos(angle)
        z = -1.0 + height
        reach = wp.sqrt(radial * radial + tangent * tangent)
        length = wp.sqrt(reach * reach + z * z)
        l1 = wp.sqrt(0.9 * 0.9 + 1.05 * 1.05)
        l2 = wp.sqrt(0.7 * 0.7 + 2.05 * 2.05)
        knee = -wp.acos(
            wp.clamp(
                (length * length - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999
            )
        )
        hip = wp.atan2(z, reach) - wp.atan2(l2 * wp.sin(knee), l1 + l2 * wp.cos(knee))
        target[e, leg * 3] = wp.atan2(tangent, radial)
        target[e, leg * 3 + 1] = wp.atan2(1.05, 0.9) - hip
        target[e, leg * 3 + 2] = wp.atan2(-2.05, 0.7) - wp.atan2(1.05, 0.9) - knee


@wp.kernel(enable_backward=False)
def reward_kernel(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    feet: wp.array2d(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    prevfeet: wp.array2d(dtype=wp.vec3),
    dt: float,
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    up = wp.quat_rotate(quat(q, e), wp.vec3(0.0, 0.0, 1.0))
    local = wp.quat_rotate_inv(quat(q, e), wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    vx = local[0] - command[e, 0]
    vy = local[1] - command[e, 1]
    yaw = v[e, 5] - command[e, 2]
    reward = (
        1.0 + 3.0 * wp.exp(-1.5 * (vx * vx + vy * vy)) + 1.6 * wp.exp(-2.0 * yaw * yaw)
    )
    reward += (
        2.0 * (1.0 - wp.abs(vx) / 3.0 - wp.abs(vy) / 1.5) + up[2] - 0.25 * wp.abs(yaw)
    )
    reward -= 3.0 * (1.0 - up[2]) + 0.6 * (q[e, 2] - 1.12) * (q[e, 2] - 1.12)
    reward -= 0.08 * v[e, 2] * v[e, 2] + 0.035 * (v[e, 3] * v[e, 3] + v[e, 4] * v[e, 4])
    for a in range(12):
        delta = actions[e, a] - previous[e, a]
        reward -= (
            0.004 * actions[e, a] * actions[e, a]
            + 0.006 * delta * delta
            + 0.00004 * v[e, 6 + a] * v[e, 6 + a]
        )
    for leg in range(4):
        p = feet[e, ids[leg]]
        error = p[2] - (0.16 + swing[e, leg])
        reward += 0.25 * wp.exp(-30.0 * error * error)
        if p[2] < 0.20:
            vel = (p - prevfeet[e, leg]) / dt
            reward -= 0.02 * (vel[0] * vel[0] + vel[1] * vel[1])
    if q[e, 2] < 0.60 or q[e, 2] > 2.4 or up[2] < 0.55:
        reward = -10.0
    rewards[e] = reward
