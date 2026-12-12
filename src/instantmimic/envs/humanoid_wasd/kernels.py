import warp as wp


@wp.func
def root_quat(q: wp.array2d(dtype=float), e: int):
    return wp.quat(q[e, 4], q[e, 5], q[e, 6], q[e, 3])


@wp.kernel(enable_backward=False)
def commands_kernel(
    commands: wp.array2d(dtype=float),
    manual: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=wp.int32),
    seed: int,
    period: int,
):
    e = wp.tid()
    if manual[e, 0] > 0.5:
        for k in range(3):
            commands[e, k] = manual[e, k + 1]
    elif steps[e] % wp.int64(period) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, wp.int32(counter[0]))
        # All commands include standing and in-place turning in training.
        moving = wp.randf(rng) > 0.2
        commands[e, 0] = wp.where(moving, wp.randf(rng, -0.5, 1.0), 0.0)
        commands[e, 1] = 0.0
        commands[e, 2] = wp.where(wp.randf(rng) > 0.3, wp.randf(rng, -0.8, 0.8), 0.0)


@wp.kernel(enable_backward=False)
def stage_kernel(
    inputs: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
):
    e, a = wp.tid()
    previous[e, a] = actions[e, a]
    actions[e, a] = wp.clamp(inputs[e, a], -3.0, 3.0)


@wp.kernel(enable_backward=False)
def apply_kernel(
    actions: wp.array2d(dtype=float),
    default: wp.array(dtype=float),
    ctrl: wp.array2d(dtype=float),
    scale: float,
):
    e, a = wp.tid()
    ctrl[e, a] = default[a] + scale * actions[e, a]


@wp.kernel(enable_backward=False)
def obs_kernel(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    commands: wp.array2d(dtype=float),
    obs: wp.array2d(dtype=float),
):
    e = wp.tid()
    quat = root_quat(q, e)
    linear = wp.quat_rotate_inv(quat, wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    gravity = wp.quat_rotate_inv(quat, wp.vec3(0.0, 0.0, -1.0))
    obs[e, 0] = q[e, 2]
    for k in range(3):
        obs[e, 1 + k] = linear[k]
        obs[e, 4 + k] = v[e, 3 + k] * 0.25
        obs[e, 7 + k] = gravity[k]
        obs[e, 10 + k] = commands[e, k]
    for k in range(q.shape[1] - 7):
        obs[e, 13 + k] = q[e, 7 + k]
    offset = 13 + q.shape[1] - 7
    for k in range(v.shape[1] - 6):
        obs[e, offset + k] = wp.clamp(v[e, 6 + k] * 0.1, -10.0, 10.0)
    offset = offset + v.shape[1] - 6
    for k in range(actions.shape[1]):
        obs[e, offset + k] = actions[e, k]


@wp.kernel(enable_backward=False)
def reward_kernel(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    commands: wp.array2d(dtype=float),
    allow_fallen: int,
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    quat = root_quat(q, e)
    up = wp.quat_rotate(quat, wp.vec3(0.0, 0.0, 1.0))
    vel = wp.quat_rotate_inv(quat, wp.vec3(v[e, 0], v[e, 1], v[e, 2]))
    vx = vel[0] - commands[e, 0]
    vy = vel[1] - commands[e, 1]
    yaw = v[e, 5] - commands[e, 2]
    track = wp.exp(-4.0 * (vx * vx + vy * vy))
    turn = wp.exp(-2.0 * yaw * yaw)
    dense = 1.0 - wp.abs(vx) - 0.5 * wp.abs(vy)
    posture = float(0.0)
    rate = float(0.0)
    for k in range(actions.shape[1]):
        weight = wp.where(k < 14, 0.02, 0.002)
        posture += weight * actions[e, k] * actions[e, k]
        delta = actions[e, k] - previous[e, k]
        rate += delta * delta
    reward = 1.0 + 1.5 * dense + 1.5 * track + 0.7 * turn + 0.5 * up[2]
    reward -= 1.0 * (1.0 - up[2]) + 0.5 * wp.abs(q[e, 2] - 0.95)
    reward -= posture + 0.005 * rate + 0.1 * v[e, 2] * v[e, 2]
    reward -= 0.02 * (v[e, 3] * v[e, 3] + v[e, 4] * v[e, 4])
    if allow_fallen == 0 and (q[e, 2] < 0.65 or up[2] < 0.5):
        reward = -5.0
    rewards[e] = reward


@wp.kernel(enable_backward=False)
def dones_kernel(
    q: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    horizon: int,
    allow_fallen: int,
    terminated: wp.array(dtype=wp.bool),
    truncated: wp.array(dtype=wp.bool),
):
    e = wp.tid()
    up = wp.quat_rotate(root_quat(q, e), wp.vec3(0.0, 0.0, 1.0))
    fallen = q[e, 2] < 0.65 or up[2] < 0.5
    # A get-up policy needs the episode to continue while the avatar is down.
    terminated[e] = fallen and allow_fallen == 0
    truncated[e] = steps[e] >= wp.int64(horizon)


@wp.kernel(enable_backward=False)
def reset_kernel(
    mask: wp.array(dtype=wp.bool),
    default_q: wp.array(dtype=float),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    default_ctrl: wp.array(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    seed: wp.array(dtype=int),
    step_counter: wp.array(dtype=int),
    pose_noise_std: float,
    joint_vel_noise_std: float,
    root_pos_noise_std: float,
    root_yaw_noise_std: float,
    root_vel_noise_std: float,
    fallen_prob: float,
    handback_qpos: wp.array2d(dtype=float),
    handback_qvel: wp.array2d(dtype=float),
    handback_count: int,
    handback_prob: float,
    terrain_heights: wp.array2d(dtype=float),
    terrain_nx: int,
    terrain_ny: int,
    terrain_tile: float,
    terrain_origin_x: float,
    terrain_origin_y: float,
    terrain_prob: float,
):
    e = wp.tid()
    if mask[e]:
        for k in range(q.shape[1]):
            q[e, k] = default_q[k]
        for k in range(v.shape[1]):
            v[e, k] = 0.0
        for k in range(ctrl.shape[1]):
            ctrl[e, k] = default_ctrl[k]
            actions[e, k] = 0.0
            previous[e, k] = 0.0

        # Terrain training: start anywhere on the course, on top of the terrain.
        # Resetting at the origin only ever shows the policy the tiles around
        # it, so ramps, stairs and ridges would never be trained on.
        if terrain_prob > 0.0 and terrain_nx > 0 and terrain_ny > 0:
            s = seed[0] + step_counter[0]
            pick_state = wp.rand_init(s, e * 4096 + 9101)
            if wp.randf(pick_state) < terrain_prob:
                x_state = wp.rand_init(s, e * 4096 + 9102)
                y_state = wp.rand_init(s, e * 4096 + 9103)
                span_x = float(terrain_nx) * terrain_tile
                span_y = float(terrain_ny) * terrain_tile
                x = (wp.randf(x_state) - 0.5) * span_x
                y = (wp.randf(y_state) - 0.5) * span_y
                i = int((x - terrain_origin_x) / terrain_tile + 0.5 * float(terrain_nx))
                j = int((y - terrain_origin_y) / terrain_tile + 0.5 * float(terrain_ny))
                i = wp.clamp(i, 0, terrain_nx - 1)
                j = wp.clamp(j, 0, terrain_ny - 1)
                q[e, 0] = x
                q[e, 1] = y
                q[e, 2] += terrain_heights[i, j]

        # Handback training: start from states recorded where a skill chain
        # handed control back to locomotion. The policy has never seen them, so
        # it topples at the handback; sampling them here makes it learn to
        # absorb that state instead.
        if handback_prob > 0.0 and handback_count > 0:
            s = seed[0] + step_counter[0]
            pick_state = wp.rand_init(s, e * 4096 + 9001)
            if wp.randf(pick_state) < handback_prob:
                index_state = wp.rand_init(s, e * 4096 + 9002)
                index = int(wp.randf(index_state) * float(handback_count))
                index = index % handback_count
                for k in range(q.shape[1]):
                    q[e, k] = handback_qpos[index, k]
                for k in range(v.shape[1]):
                    v[e, k] = handback_qvel[index, k]
                # The recorded states sit wherever the chain ran; training starts
                # at the origin and the yaw noise randomises the heading.
                q[e, 0] = 0.0
                q[e, 1] = 0.0

        # Recovery training: start from states a skill can leave behind (a
        # kicked pose, residual joint and root momentum, a turned root) instead
        # of only from the default standing pose.
        if (
            pose_noise_std != 0.0
            or joint_vel_noise_std != 0.0
            or root_pos_noise_std != 0.0
            or root_yaw_noise_std != 0.0
            or root_vel_noise_std != 0.0
        ):
            s = seed[0] + step_counter[0]
            if pose_noise_std != 0.0:
                for k in range(7, q.shape[1]):
                    state = wp.rand_init(s, e * 4096 + k)
                    q[e, k] += wp.randn(state) * pose_noise_std
            if joint_vel_noise_std != 0.0:
                for k in range(6, v.shape[1]):
                    state = wp.rand_init(s, e * 4096 + 2048 + k)
                    v[e, k] += wp.randn(state) * joint_vel_noise_std
            if root_pos_noise_std != 0.0:
                state = wp.rand_init(s, e * 4096 + 7001)
                q[e, 0] += wp.randn(state) * root_pos_noise_std
                state = wp.rand_init(s, e * 4096 + 7002)
                q[e, 1] += wp.randn(state) * root_pos_noise_std
            if root_yaw_noise_std != 0.0:
                state = wp.rand_init(s, e * 4096 + 7003)
                angle = wp.randn(state) * root_yaw_noise_std
                half = 0.5 * angle
                cy = wp.cos(half)
                sy = wp.sin(half)
                w = q[e, 3]
                x = q[e, 4]
                y = q[e, 5]
                z = q[e, 6]
                q[e, 3] = cy * w - sy * z
                q[e, 4] = cy * x - sy * y
                q[e, 5] = cy * y + sy * x
                q[e, 6] = cy * z + sy * w
            if root_vel_noise_std != 0.0:
                for k in range(6):
                    state = wp.rand_init(s, e * 4096 + 7100 + k)
                    v[e, k] += wp.randn(state) * root_vel_noise_std

        # Get-up training: with probability fallen_prob the avatar starts lying
        # on the floor with a random heading and limb pose, so the policy has to
        # learn to stand up instead of only to walk.
        if fallen_prob > 0.0:
            s = seed[0] + step_counter[0]
            state = wp.rand_init(s, e * 4096 + 8001)
            if wp.randf(state) < fallen_prob:
                yaw_state = wp.rand_init(s, e * 4096 + 8002)
                yaw = (wp.randf(yaw_state) * 2.0 - 1.0) * 3.14159265
                tilt_state = wp.rand_init(s, e * 4096 + 8003)
                # Sample the whole difficulty range: nearly upright crouches are
                # easy, fully prone states are hard. A single fixed prone angle
                # gives no gradient towards standing up.
                tilt = 0.25 + wp.randf(tilt_state) * (1.5707963 + 0.35 - 0.25)
                roll_state = wp.rand_init(s, e * 4096 + 8004)
                roll = wp.randf(roll_state) * 6.2831853
                # Lay the body down about a horizontal axis at a random angle.
                ax = wp.cos(roll)
                ay = wp.sin(roll)
                half = 0.5 * tilt
                st = wp.sin(half)
                ct = wp.cos(half)
                tilt_q = wp.vec4(ct, ax * st, ay * st, 0.0)
                yaw_q = wp.vec4(
                    wp.cos(0.5 * yaw), 0.0, 0.0, wp.sin(0.5 * yaw)
                )
                w = tilt_q[0] * yaw_q[0] - tilt_q[1] * yaw_q[1] - tilt_q[2] * yaw_q[2] - tilt_q[3] * yaw_q[3]
                x = tilt_q[0] * yaw_q[1] + tilt_q[1] * yaw_q[0] + tilt_q[2] * yaw_q[3] - tilt_q[3] * yaw_q[2]
                y = tilt_q[0] * yaw_q[2] - tilt_q[1] * yaw_q[3] + tilt_q[2] * yaw_q[0] + tilt_q[3] * yaw_q[1]
                z = tilt_q[0] * yaw_q[3] + tilt_q[1] * yaw_q[2] - tilt_q[2] * yaw_q[1] + tilt_q[3] * yaw_q[0]
                q[e, 3] = w
                q[e, 4] = x
                q[e, 5] = y
                q[e, 6] = z
                height_state = wp.rand_init(s, e * 4096 + 8005)
                q[e, 2] = 0.18 + 0.10 * wp.randf(height_state)
                for k in range(7, q.shape[1]):
                    joint_state = wp.rand_init(s, e * 4096 + 8100 + k)
                    q[e, k] += wp.randn(joint_state) * 0.4
                for k in range(v.shape[1]):
                    v[e, k] = 0.0
