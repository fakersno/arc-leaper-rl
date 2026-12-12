"""GPU command curriculum and transition rewards; no root-state overrides."""

import warp as wp

from instantmimic.envs.humanoid_natural.kernels import sole_height
from instantmimic.envs.humanoid_wasd.kernels import root_quat


@wp.kernel(enable_backward=False)
def commands_kernel(
    commands: wp.array2d(dtype=float),
    manual: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    seed: int,
    dt: float,
):
    e = wp.tid()
    if manual[e, 0] > 0.5:
        for j in range(3):
            commands[e, j] = manual[e, j + 1]
    else:
        # Mixed 0.8s, 1.5s and 3s holds include transient and steady walking.
        group = e % 4
        period = int(90)
        if group == 0:
            period = 24
        elif group == 1:
            period = 45
        step = int(steps[e])
        stage = (step // period + e * 7 + seed) % 8
        forward, yaw = float(0.0), float(0.0)
        if stage == 1:
            forward = 0.4
        elif stage == 2:
            forward, yaw = 0.8, 0.6
        elif stage == 3:
            forward, yaw = 1.15, -0.6
        elif stage == 5:
            forward = -0.4
        elif stage == 6:
            yaw = 0.6
        elif stage == 7:
            forward, yaw = 0.8, -0.6
        if group == 3 and stage != 0 and stage != 4:
            # Continuous curvature changes, beyond discrete left/right switches.
            yaw = 0.7 * wp.sin(float(step) * dt * 1.6 + float(e % 7))
        if step < 12 and e % 2 == 0:
            forward, yaw = 0.0, 0.0
        commands[e, 0] = forward
        commands[e, 1] = 0.0
        commands[e, 2] = yaw


@wp.kernel(enable_backward=False)
def transition_reward_kernel(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    commands: wp.array2d(dtype=float),
    history: wp.array2d(dtype=float),
    dt: float,
    yaw_acceleration_scale: float,
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    quat = root_quat(q, e)
    vel = wp.quat_rotate_inv(quat, wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    up = wp.quat_rotate(quat, wp.vec3(0.0, 0.0, 1.0))
    error = vel[0] - commands[e, 0]
    yaw_error = v[e, 5] - commands[e, 2]
    value = 3.5 * wp.exp(-6.0 * (error * error + vel[1] * vel[1]))
    value += 1.2 * wp.exp(-3.0 * yaw_error * yaw_error)
    value -= 0.7 * wp.abs(error) + 0.5 * wp.abs(vel[1])
    if wp.abs(commands[e, 0]) < 0.05:
        value -= 2.5 * (vel[0] * vel[0] + vel[1] * vel[1])
    if wp.abs(commands[e, 2]) < 0.05:
        value -= 0.3 * v[e, 5] * v[e, 5]
    # Angular acceleration penalty limits oscillation, without slowing intentional
    # linear acceleration or braking. History is cleared at physical resets.
    angular_acceleration = (v[e, 5] - history[e, 2]) / dt
    value -= yaw_acceleration_scale * wp.min(
        angular_acceleration * angular_acceleration, 400.0
    )
    history[e, 0] = vel[0]
    history[e, 1] = vel[1]
    history[e, 2] = v[e, 5]
    if q[e, 2] >= 0.65 and up[2] >= 0.5:
        rewards[e] += value


@wp.kernel(enable_backward=False)
def reset_transition_kernel(
    mask: wp.array(dtype=wp.bool),
    filtered: wp.array2d(dtype=float),
    history: wp.array2d(dtype=float),
):
    e = wp.tid()
    if mask[e]:
        for j in range(3):
            filtered[e, j] = 0.0
            history[e, j] = 0.0


@wp.kernel(enable_backward=False)
def reference_kernel(
    command: wp.array2d(dtype=float),
    filtered: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    idle: wp.array(dtype=float),
    walk: wp.array2d(dtype=float),
    march: wp.array2d(dtype=float),
    walk_feet: wp.array2d(dtype=float),
    march_feet: wp.array2d(dtype=float),
    walk_height: wp.array(dtype=float),
    march_height: wp.array(dtype=float),
    speed: float,
    idle_height: float,
    dt: float,
    advance: int,
    target: wp.array2d(dtype=float),
    feet: wp.array2d(dtype=float),
    height: wp.array(dtype=float),
):
    e = wp.tid()
    if advance != 0:
        # Slew only the reference. The policy sees and is rewarded against the
        # immediate user command, so smoothing cannot mask tracking latency.
        target_v, target_yaw = command[e, 0], command[e, 2]
        braking = (
            wp.abs(target_v) < wp.abs(filtered[e, 0]) or target_v * filtered[e, 0] < 0.0
        )
        limit = wp.where(braking, 3.5, 2.0) * dt
        filtered[e, 0] += wp.clamp(target_v - filtered[e, 0], -limit, limit)
        filtered[e, 2] += wp.clamp(target_yaw - filtered[e, 2], -3.0 * dt, 3.0 * dt)
    forward, turn = filtered[e, 0], filtered[e, 2]
    moving = wp.abs(forward) > 0.06 or wp.abs(turn) > 0.08
    desired_blend = wp.where(moving, 1.0, 0.0)
    if advance != 0:
        blend_time = wp.where(moving, 0.30, 0.18)
        state[e, 1] += wp.clamp(
            desired_blend - state[e, 1], -dt / blend_time, dt / blend_time
        )
        if moving:
            rate = wp.max(wp.abs(forward) / speed, 0.6 * wp.abs(turn) / 0.6)
            rate = wp.max(rate, 0.6)
            if forward < -0.06:
                rate = -rate
            state[e, 2] = rate
            desired_walk = wp.clamp(wp.abs(forward) / 0.25, 0.0, 1.0)
            state[e, 4] += wp.clamp(desired_walk - state[e, 4], -0.12, 0.12)
            amplitude = wp.where(
                wp.abs(forward) > 0.06,
                wp.clamp(wp.abs(forward) / (wp.abs(rate) * speed), 0.25, 1.0),
                1.0,
            )
            state[e, 3] += wp.clamp(amplitude - state[e, 3], -0.12, 0.12)
        state[e, 0] += state[e, 2] * state[e, 1]
    frames = walk.shape[0]
    phase = state[e, 0] - wp.floor(state[e, 0] / float(frames)) * float(frames)
    state[e, 0] = phase
    i = int(wp.floor(phase))
    j = (i + 1) % frames
    alpha = phase - float(i)
    blend = state[e, 1]
    amplitude = wp.max(state[e, 3], 0.25)
    walk_mix = state[e, 4]
    for a in range(target.shape[1]):
        w = wp.lerp(walk[i, a], walk[j, a], alpha)
        m = wp.lerp(march[i, a], march[j, a], alpha)
        pose = wp.lerp(m, w, walk_mix)
        target[e, a] = idle[a] + blend * amplitude * (pose - idle[a])
    for a in range(2):
        w = wp.lerp(walk_feet[i, a], walk_feet[j, a], alpha)
        m = wp.lerp(march_feet[i, a], march_feet[j, a], alpha)
        feet[e, a] = 0.005 + blend * amplitude * amplitude * wp.max(
            0.0, wp.lerp(m, w, walk_mix)
        )
    h = wp.lerp(
        wp.lerp(march_height[i], march_height[j], alpha),
        wp.lerp(walk_height[i], walk_height[j], alpha),
        walk_mix,
    )
    height[e] = wp.lerp(idle_height, h, blend * amplitude)


@wp.kernel(enable_backward=False)
def gait_reward_kernel(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    joint_angles: wp.array2d(dtype=float),
    reference: wp.array2d(dtype=float),
    target_feet: wp.array2d(dtype=float),
    target_height: wp.array(dtype=float),
    geom_pos: wp.array2d(dtype=wp.vec3),
    geom_mat: wp.array2d(dtype=wp.mat33),
    foot_ids: wp.array(dtype=int),
    previous_feet: wp.array2d(dtype=wp.vec3),
    actions: wp.array2d(dtype=float),
    previous_actions: wp.array2d(dtype=float),
    commands: wp.array2d(dtype=float),
    dt: float,
    slip_scale: float,
    reward: wp.array(dtype=float),
):
    e = wp.tid()
    quat = root_quat(q, e)
    up = wp.quat_rotate(quat, wp.vec3(0.0, 0.0, 1.0))
    vel = wp.quat_rotate_inv(quat, wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    speed_error = (vel[0] - commands[e, 0]) ** 2.0 + vel[1] ** 2.0
    yaw_error = (v[e, 5] - commands[e, 2]) ** 2.0
    pose_error, regularization, smoothness = float(0.0), float(0.0), float(0.0)
    for a in range(28):
        error = joint_angles[e, a] - reference[e, a]
        pose_error += error * error
        regularization += actions[e, a] * actions[e, a]
        delta = actions[e, a] - previous_actions[e, a]
        smoothness += delta * delta
    foot_error, slip = float(0.0), float(0.0)
    for foot in range(2):
        g = foot_ids[foot]
        position = geom_pos[e, g]
        z = sole_height(position, geom_mat[e, g])
        difference = z - target_feet[e, foot]
        foot_error += difference * difference
        velocity = (position - previous_feet[e, foot]) / dt
        if z < 0.02:
            slip += wp.min(velocity[0] * velocity[0] + velocity[1] * velocity[1], 2.0)
        previous_feet[e, foot] = position
    value = 4.0 * wp.exp(-8.0 * pose_error / 28.0)
    value += 1.5 * wp.exp(-4.0 * speed_error) + 0.8 * wp.exp(-2.0 * yaw_error)
    value += wp.exp(-400.0 * foot_error) + 0.5 * up[2]
    value -= 2.0 * (1.0 - up[2]) + 2.0 * (q[e, 2] - target_height[e]) ** 2.0
    value -= slip_scale * slip + 0.015 * regularization + 0.005 * smoothness
    value -= 0.1 * v[e, 2] ** 2.0 + 0.04 * (v[e, 3] ** 2.0 + v[e, 4] ** 2.0)
    if q[e, 2] < 0.65 or up[2] < 0.5:
        value = -5.0
    reward[e] = value
