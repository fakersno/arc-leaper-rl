"""Allocation-free GPU gait, observation, reward and reset kernels."""

import warp as wp


@wp.func
def quat(q: wp.array2d(dtype=float), e: int):
    return wp.quat(q[e, 4], q[e, 5], q[e, 6], q[e, 3])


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
    if manual[e, 0] > 0.5:
        for k in range(3):
            command[e, k] = manual[e, k + 1]
    elif steps[e] % wp.int64(120) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, counter[0])
        mode = wp.randf(rng)
        command[e, 0] = 0.0
        command[e, 1] = 0.0
        command[e, 2] = 0.0
        if mode > 0.15:
            command[e, 0] = wp.randf(rng, 0.25, 1.0)
            if mode > 0.88:
                command[e, 0] = wp.randf(rng, -0.5, -0.2)
            if wp.randf(rng) > 0.5:
                command[e, 2] = wp.randf(rng, -0.45, 0.45)
        elif mode > 0.08:
            command[e, 2] = wp.randf(rng, -0.4, 0.4)
    for k in range(3):
        delta = command[e, k] - smooth[e, k]
        smooth[e, k] += wp.clamp(delta, -0.025, 0.025)


@wp.kernel(enable_backward=False)
def gait_kernel(
    smooth: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    target: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    dt: float,
):
    e = wp.tid()
    motion = wp.abs(smooth[e, 0]) + wp.abs(smooth[e, 2])
    amp = wp.min(motion * 8.0, 1.0)
    frequency = 0.70 + 0.15 * wp.min(motion, 1.0)
    phase[e] = wp.frac(phase[e] + dt * frequency * amp)
    for leg in range(4):
        angle = wp.float32(0.7853981634)
        offset = wp.float32(0.0)
        if leg == 1:
            angle = -0.7853981634
            offset = 0.5
        elif leg == 2:
            angle = 2.3561944902
            offset = 0.75
        elif leg == 3:
            angle = -2.3561944902
            offset = 0.25
        p = wp.frac(phase[e] + offset)
        u = wp.clamp((p - 0.75) / 0.25, 0.0, 1.0)
        travel = 0.5 - p / 0.75
        height = float(0.0)
        if p > 0.75:
            travel = -0.5 + u - wp.sin(6.283185307 * u) / 6.283185307
            height = 0.28 * wp.sin(3.141592654 * u) * amp
        swing[e, leg] = height
        foot_x = 2.06 * wp.cos(angle)
        foot_y = 2.06 * wp.sin(angle)
        vx = smooth[e, 0] - smooth[e, 2] * foot_y
        vy = smooth[e, 1] + smooth[e, 2] * foot_x
        dx = vx * 0.75 / frequency * travel
        dy = vy * 0.75 / frequency * travel
        radial = 1.60 + dx * wp.cos(angle) + dy * wp.sin(angle)
        tangential = -dx * wp.sin(angle) + dy * wp.cos(angle)
        z = -1.0 + height
        reach = wp.sqrt(radial * radial + tangential * tangential)
        length = wp.sqrt(reach * reach + z * z)
        l1 = wp.sqrt(0.9 * 0.9 + 1.05 * 1.05)
        l2 = wp.sqrt(0.7 * 0.7 + 2.05 * 2.05)
        knee = -wp.acos(
            wp.clamp(
                (length * length - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999
            )
        )
        hip = wp.atan2(z, reach) - wp.atan2(l2 * wp.sin(knee), l1 + l2 * wp.cos(knee))
        target[e, leg * 3] = wp.atan2(tangential, radial)
        target[e, leg * 3 + 1] = wp.atan2(1.05, 0.9) - hip
        target[e, leg * 3 + 2] = wp.atan2(-2.05, 0.7) - wp.atan2(1.05, 0.9) - knee


@wp.kernel(enable_backward=False)
def stage_kernel(
    inputs: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
):
    e, a = wp.tid()
    previous[e, a] = actions[e, a]
    actions[e, a] = wp.clamp(inputs[e, a], -2.0, 2.0)


@wp.kernel(enable_backward=False)
def apply_kernel(
    actions: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    scale: float,
):
    e, a = wp.tid()
    ctrl[e, a] = target[e, a] + scale * actions[e, a]


@wp.kernel(enable_backward=False)
def apply_annealed_kernel(
    actions: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    neutral: wp.array(dtype=float),
    ctrl: wp.array2d(dtype=float),
    counter: wp.array(dtype=int),
    start_step: int,
    span_steps: int,
    scale_from: float,
    scale_to: float,
):
    """Anneal the actuator command from IK-reference residual to direct joint targets.

    progress 0 keeps ``target + scale_from * action`` (the residual contract);
    progress 1 commands ``neutral + scale_to * action`` so the policy alone
    drives every joint and the reference formula only remains a training signal.
    """
    e, a = wp.tid()
    span = wp.max(float(span_steps), 1.0)
    x = wp.clamp(float(counter[0] - start_step) / span, 0.0, 1.0)
    ramp = x * x * (3.0 - 2.0 * x)
    scale = scale_from + (scale_to - scale_from) * ramp
    ctrl[e, a] = (1.0 - ramp) * target[e, a] + ramp * neutral[a] + scale * actions[e, a]


@wp.kernel(enable_backward=False)
def obs_kernel(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    target: wp.array2d(dtype=float),
    obs: wp.array2d(dtype=float),
):
    e = wp.tid()
    linear = wp.quat_rotate_inv(quat(q, e), wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    gravity = wp.quat_rotate_inv(quat(q, e), wp.vec3(0.0, 0.0, -1.0))
    obs[e, 0] = q[e, 2]
    for k in range(3):
        obs[e, 1 + k] = linear[k]
        obs[e, 4 + k] = v[e, 3 + k] * 0.25
        obs[e, 7 + k] = gravity[k]
        obs[e, 10 + k] = command[e, k]
    for k in range(12):
        obs[e, 13 + k] = q[e, 7 + k]
        obs[e, 25 + k] = wp.clamp(v[e, 6 + k] * 0.1, -5.0, 5.0)
        obs[e, 37 + k] = actions[e, k]
        obs[e, 51 + k] = target[e, k]
    obs[e, 49] = wp.sin(phase[e] * 6.283185307)
    obs[e, 50] = wp.cos(phase[e] * 6.283185307)


@wp.kernel(enable_backward=False)
def snapshot_feet(
    positions: wp.array2d(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    previous: wp.array2d(dtype=wp.vec3),
):
    e, leg = wp.tid()
    previous[e, leg] = positions[e, ids[leg]]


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
    reward = 1.0 + 3.0 * wp.exp(-3.0 * (vx * vx + vy * vy)) + wp.exp(-4.0 * yaw * yaw)
    reward += 1.5 * (1.0 - wp.abs(vx) - wp.abs(vy)) + 1.0 * up[2]
    reward -= 3.0 * (1.0 - up[2]) + 0.8 * (q[e, 2] - 1.17) * (q[e, 2] - 1.17)
    reward -= 0.2 * v[e, 2] * v[e, 2] + 0.08 * (v[e, 3] * v[e, 3] + v[e, 4] * v[e, 4])
    for a in range(12):
        delta = actions[e, a] - previous[e, a]
        reward -= (
            0.008 * actions[e, a] * actions[e, a]
            + 0.012 * delta * delta
            + 0.0001 * v[e, 6 + a] * v[e, 6 + a]
        )
    for leg in range(4):
        p = feet[e, ids[leg]]
        error = p[2] - (0.16 + swing[e, leg])
        reward += 0.25 * wp.exp(-30.0 * error * error)
        if p[2] < 0.20:
            vel = (p - prevfeet[e, leg]) / dt
            reward -= 0.03 * (vel[0] * vel[0] + vel[1] * vel[1])
    if q[e, 2] < 0.60 or q[e, 2] > 2.4 or up[2] < 0.55:
        reward = -10.0
    rewards[e] = reward


@wp.kernel(enable_backward=False)
def dones_kernel(
    q: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    horizon: int,
    terminated: wp.array(dtype=wp.bool),
    truncated: wp.array(dtype=wp.bool),
):
    e = wp.tid()
    up = wp.quat_rotate(quat(q, e), wp.vec3(0.0, 0.0, 1.0))
    terminated[e] = q[e, 2] < 0.60 or q[e, 2] > 2.4 or up[2] < 0.55
    truncated[e] = steps[e] >= wp.int64(horizon)


@wp.kernel(enable_backward=False)
def reset_kernel(
    mask: wp.array(dtype=wp.bool),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    counter: wp.array(dtype=int),
    seed: int,
):
    e = wp.tid()
    if mask[e]:
        rng = wp.rand_init(seed + e * 257, counter[0])
        yaw = wp.randf(rng, -3.14159, 3.14159)
        for j in range(q.shape[1]):
            q[e, j] = 0.0
        q[e, 2] = 1.17
        q[e, 3] = wp.cos(yaw * 0.5)
        q[e, 6] = wp.sin(yaw * 0.5)
        for j in range(v.shape[1]):
            v[e, j] = 0.0
        for j in range(12):
            q[e, 7 + j] = wp.randf(rng, -0.015, 0.015)
            ctrl[e, j] = 0.0
            target[e, j] = 0.0
            actions[e, j] = 0.0
            previous[e, j] = 0.0
        for j in range(3):
            smooth[e, j] = 0.0
        phase[e] = wp.randf(rng)
