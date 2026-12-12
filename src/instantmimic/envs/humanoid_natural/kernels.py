import warp as wp

from instantmimic.envs.humanoid_wasd.kernels import root_quat


@wp.kernel(enable_backward=False)
def reference_kernel(
    command: wp.array2d(dtype=float),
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
    forward, turn = command[e, 0], command[e, 2]
    moving = wp.abs(forward) > 0.06 or wp.abs(turn) > 0.08
    desired_blend = wp.where(moving, 1.0, 0.0)
    if advance != 0:
        # Starting to walk is quick, but stopping has to be gradual: the avatar
        # carries momentum, and a reference that snaps to the standing pose in
        # 0.35 s is what topples it when the player releases the keys.
        blend_rate = wp.where(
            desired_blend > state[e, 1], dt / 0.35, dt / 1.2
        )
        state[e, 1] += wp.clamp(
            desired_blend - state[e, 1], -blend_rate, blend_rate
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
def action_kernel(
    actions: wp.array2d(dtype=float),
    reference: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    scale: float,
):
    e, a = wp.tid()
    ctrl[e, a] = reference[e, a] + scale * actions[e, a]


@wp.kernel(enable_backward=False)
def observation_kernel(
    state: wp.array2d(dtype=float),
    reference: wp.array2d(dtype=float),
    frames: int,
    obs: wp.array2d(dtype=float),
):
    e = wp.tid()
    for a in range(28):
        obs[e, 105 + a] = reference[e, a]
    angle = state[e, 0] / float(frames) * 2.0 * wp.pi
    obs[e, 133] = wp.sin(angle)
    obs[e, 134] = wp.cos(angle)
    obs[e, 135] = state[e, 1]


@wp.func
def sole_height(position: wp.vec3, matrix: wp.mat33):
    extent = (
        wp.abs(matrix[2, 0]) * 0.0885
        + wp.abs(matrix[2, 1]) * 0.045
        + wp.abs(matrix[2, 2]) * 0.0275
    )
    return position[2] - extent


@wp.kernel(enable_backward=False)
def reward_kernel(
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
    allow_fallen: int,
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
    standing = 4.0 * wp.exp(-8.0 * pose_error / 28.0)
    standing += 1.5 * wp.exp(-4.0 * speed_error) + 0.8 * wp.exp(-2.0 * yaw_error)
    standing += wp.exp(-400.0 * foot_error)
    if allow_fallen == 1:
        # Get-up shaping. The gait-pose term alone is satisfiable while lying,
        # which makes "stay down in a gait pose" a stable optimum. Gate every
        # standing term on uprightness and pay for uprightness and height while
        # the avatar is down, so the only way to raise the reward is to stand.
        gate = wp.clamp((up[2] - 0.35) / 0.45, 0.0, 1.0)
        height_ratio = wp.min(q[e, 2] / wp.max(target_height[e], 0.1), 1.0)
        getup = 4.0 * up[2] + 4.0 * height_ratio
        value = gate * standing + (1.0 - gate) * getup + 0.5 * up[2]
    else:
        value = standing + 0.5 * up[2]
    value -= 2.0 * (1.0 - up[2]) + 2.0 * (q[e, 2] - target_height[e]) ** 2.0
    value -= 0.7 * slip + 0.015 * regularization + 0.005 * smoothness
    value -= 0.1 * v[e, 2] ** 2.0 + 0.04 * (v[e, 3] ** 2.0 + v[e, 4] ** 2.0)
    if allow_fallen == 0 and (q[e, 2] < 0.65 or up[2] < 0.5):
        value = -5.0
    reward[e] = value


@wp.kernel(enable_backward=False)
def reset_phase_kernel(mask: wp.array(dtype=wp.bool), state: wp.array2d(dtype=float)):
    e = wp.tid()
    if mask[e]:
        for k in range(state.shape[1]):
            state[e, k] = 0.0
        state[e, 3] = 1.0


@wp.kernel(enable_backward=False)
def reset_feet_kernel(
    mask: wp.array(dtype=wp.bool),
    positions: wp.array2d(dtype=wp.vec3),
    foot_ids: wp.array(dtype=int),
    previous: wp.array2d(dtype=wp.vec3),
):
    e, f = wp.tid()
    if mask[e]:
        previous[e, f] = positions[e, foot_ids[f]]
