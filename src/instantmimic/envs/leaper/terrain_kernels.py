"""Terrain sensing, terrain-relative rewards and collision-consistent foot IK."""

import warp as wp

from .kernels import quat


@wp.func
def sample(
    h: wp.array2d(dtype=float), x: float, y: float, hx: float, hy: float, spacing: float
):
    gx = wp.clamp((x + hx) / spacing, 0.0, float(h.shape[1]) - 1.00001)
    gy = wp.clamp((y + hy) / spacing, 0.0, float(h.shape[0]) - 1.00001)
    ix = int(gx)
    iy = int(gy)
    fx = gx - float(ix)
    fy = gy - float(iy)
    a = h[iy, ix]
    b = h[iy, ix + 1]
    c = h[iy + 1, ix]
    d = h[iy + 1, ix + 1]
    value = a * (1.0 - fy) + c * (fy - fx) + d * fx
    if fx >= fy:
        value = a * (1.0 - fx) + b * (fx - fy) + d * fy
    return value


@wp.func
def heading(q: wp.array2d(dtype=float), e: int):
    f = wp.quat_rotate(quat(q, e), wp.vec3(1.0, 0.0, 0.0))
    inv = 1.0 / wp.max(wp.sqrt(f[0] * f[0] + f[1] * f[1]), 0.0001)
    return wp.vec3(f[0] * inv, f[1] * inv, 0.0)


@wp.func
def ground_mean(
    h: wp.array2d(dtype=float),
    x: float,
    y: float,
    cs: float,
    sn: float,
    hx: float,
    hy: float,
    spacing: float,
):
    mean = float(0.0)
    for leg in range(4):
        sx = wp.where(leg < 2, 1.0, -1.0)
        sy = wp.where(leg % 2 == 0, 1.0, -1.0)
        px = sx * 1.45664
        py = sy * 1.45664
        mean += 0.25 * sample(
            h, x + cs * px - sn * py, y + sn * px + cs * py, hx, hy, spacing
        )
    return mean


@wp.func
def ik(radial: float, tangent: float, z: float):
    reach = wp.sqrt(radial * radial + tangent * tangent)
    length = wp.sqrt(reach * reach + z * z)
    l1 = wp.sqrt(0.9 * 0.9 + 1.05 * 1.05)
    l2 = wp.sqrt(0.7 * 0.7 + 2.05 * 2.05)
    knee = -wp.acos(
        wp.clamp((length * length - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.999, 0.999)
    )
    hip = wp.atan2(z, reach) - wp.atan2(l2 * wp.sin(knee), l1 + l2 * wp.cos(knee))
    return wp.vec3(
        wp.clamp(wp.atan2(tangent, radial), -0.70, 0.70),
        wp.clamp(wp.atan2(1.05, 0.9) - hip, -0.65, 0.65),
        wp.clamp(wp.atan2(-2.05, 0.7) - wp.atan2(1.05, 0.9) - knee, -0.80, 0.80),
    )


@wp.kernel(enable_backward=False)
def ground_kernel(
    q: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
):
    e = wp.tid()
    f = heading(q, e)
    state[e, 0] = ground_mean(h, q[e, 0], q[e, 1], f[0], f[1], hx, hy, spacing)
    state[e, 1] = sample(h, q[e, 0], q[e, 1], hx, hy, spacing)
    low = wp.float32(1000.0)
    high = wp.float32(-1000.0)
    for leg in range(4):
        sx = wp.where(leg < 2, 1.0, -1.0) * 1.45664
        sy = wp.where(leg % 2 == 0, 1.0, -1.0) * 1.45664
        z = sample(
            h,
            q[e, 0] + f[0] * sx - f[1] * sy,
            q[e, 1] + f[1] * sx + f[0] * sy,
            hx,
            hy,
            spacing,
        )
        low = wp.min(low, z)
        high = wp.max(high, z)
    state[e, 2] = high - low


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
    period = 60 + (e % 3) * 30
    if manual[e, 0] > 0.5:
        for j in range(3):
            command[e, j] = manual[e, j + 1]
    elif steps[e] % wp.int64(period) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, counter[0])
        top = wp.where(state[e, 3] < 0.5, 4.5, 1.8)
        mode = wp.randf(rng)
        command[e, 0] = 0.0
        command[e, 1] = 0.0
        command[e, 2] = 0.0
        if mode > 0.15:
            command[e, 0] = wp.randf(rng, 0.35, top)
            if mode > 0.85:
                command[e, 0] = -wp.randf(rng, 0.35, 1.35)
            if wp.randf(rng) > 0.45:
                command[e, 2] = wp.randf(rng, -0.6, 0.6)
        elif mode > 0.08:
            command[e, 2] = wp.randf(rng, -0.65, 0.65)
    for j in range(3):
        rate = wp.where(j == 2, 0.10, 0.12)
        smooth[e, j] += wp.clamp(command[e, j] - smooth[e, j], -rate, rate)


@wp.kernel(enable_backward=False)
def foot_reference(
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
    f = heading(q, e)
    wx = q[e, 0] + f[0] * px - f[1] * py
    wy = q[e, 1] + f[1] * px + f[0] * py
    ground = sample(h, wx, wy, hx, hy, spacing)
    if swing[e, leg] > 0.001:
        # Look ahead over an approaching riser before the toe reaches its edge.
        dx = f[0] * smooth[e, 0] * 0.18
        dy = f[1] * smooth[e, 0] * 0.18
        upcoming = wp.max(
            sample(h, wx + dx, wy + dy, hx, hy, spacing),
            sample(h, wx + 0.5 * dx, wy + 0.5 * dy, hx, hy, spacing),
        )
        ground = wp.max(ground, upcoming)
    clearance = swing[e, leg] * (1.0 + wp.min(state[e, 2], 0.7))
    worldvec = wp.vec3(
        wx - q[e, 0], wy - q[e, 1], ground - state[e, 0] - 1.12 + 0.16 + clearance
    )
    local = wp.quat_rotate_inv(quat(q, e), worldvec)
    rx = local[0] - 0.46 * ca
    ry = local[1] - 0.46 * sa
    solution = ik(rx * ca + ry * sa, -rx * sa + ry * ca, local[2] - 0.10)
    for j in range(3):
        target[e, leg * 3 + j] = solution[j]
    swing[e, leg] = clearance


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
        x = (float(j // 9) - 4.0) * 0.75
        y = (float(j % 9) - 4.0) * 0.75
        z = sample(
            h,
            q[e, 0] + f[0] * x - f[1] * y,
            q[e, 1] + f[1] * x + f[0] * y,
            hx,
            hy,
            spacing,
        )
        obs[e, 63 + j] = wp.clamp(z - state[e, 0], -2.0, 2.0)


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
    state: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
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
        1.0 + 3.0 * wp.exp(-2.0 * (vx * vx + vy * vy)) + 1.5 * wp.exp(-2.0 * yaw * yaw)
    )
    reward += (
        2.0 * (1.0 - wp.abs(vx) / 3.0 - wp.abs(vy) / 1.5) + up[2] - 0.25 * wp.abs(yaw)
    )
    relative = q[e, 2] - state[e, 0]
    reward -= 2.0 * (1.0 - up[2]) + 0.8 * (relative - 1.12) * (relative - 1.12)
    reward -= 0.035 * (v[e, 3] * v[e, 3] + v[e, 4] * v[e, 4])
    for a in range(12):
        delta = actions[e, a] - previous[e, a]
        reward -= (
            0.004 * actions[e, a] * actions[e, a]
            + 0.008 * delta * delta
            + 0.00005 * v[e, 6 + a] * v[e, 6 + a]
        )
    for leg in range(4):
        p = feet[e, ids[leg]]
        ground = sample(h, p[0], p[1], hx, hy, spacing)
        error = p[2] - ground - (0.16 + swing[e, leg])
        reward += 0.25 * wp.exp(-20.0 * error * error)
        if p[2] - ground < 0.20:
            vel = (p - prevfeet[e, leg]) / dt
            reward -= 0.025 * (vel[0] * vel[0] + vel[1] * vel[1])
    if relative < 0.50 or relative > 2.4 or up[2] < 0.45:
        reward = -10.0
    rewards[e] = reward


@wp.kernel(enable_backward=False)
def dones(
    q: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    horizon: int,
    hx: float,
    hy: float,
    terminated: wp.array(dtype=wp.bool),
    truncated: wp.array(dtype=wp.bool),
):
    e = wp.tid()
    up = wp.quat_rotate(quat(q, e), wp.vec3(0.0, 0.0, 1.0))
    relative = q[e, 2] - state[e, 0]
    terminated[e] = relative < 0.5 or relative > 2.4 or up[2] < 0.45
    truncated[e] = (
        steps[e] >= wp.int64(horizon)
        or wp.abs(q[e, 0]) > hx - 4.0
        or wp.abs(q[e, 1]) > hy - 4.0
    )


@wp.kernel(enable_backward=False)
def reset(
    mask: wp.array(dtype=wp.bool),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    state: wp.array2d(dtype=float),
    spawn: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    counter: wp.array(dtype=int),
    seed: int,
    atlas_mode: int,
    family: int,
    family_count: int,
    patch_size: float,
    curriculum_interval: int,
):
    e = wp.tid()
    if mask[e]:
        rng = wp.rand_init(seed + e * 257, counter[0])
        level = 0
        kind = family
        x = float(0.0)
        y = float(0.0)
        yaw = wp.randf(rng, -3.14159265, 3.14159265)
        if atlas_mode > 0:
            maximum = wp.min(counter[0] // curriculum_interval, 2)
            level = int(wp.randf(rng) * float(maximum + 1))
            kind = e % family_count
            # Keep half the batch on the full atlas, oversample uneven footholds.
            if atlas_mode == 2 and e % 2 == 0:
                kind = 4  # rubble
                if e % 6 == 2:
                    kind = 7  # pits
                elif e % 6 == 4:
                    kind = 3  # cross slope
            x = -hx + (float(kind) + 0.5) * patch_size + wp.randf(rng, -6.0, 6.0)
            y = -hy + (float(level) + 0.5) * patch_size + wp.randf(rng, -5.0, 5.0)
        if spawn[e, 0] > 0.5:
            x = spawn[e, 1]
            y = spawn[e, 2]
            yaw = spawn[e, 3]
        cs = wp.cos(yaw)
        sn = wp.sin(yaw)
        mean = ground_mean(h, x, y, cs, sn, hx, hy, spacing)
        for j in range(q.shape[1]):
            q[e, j] = 0.0
        q[e, 0] = x
        q[e, 1] = y
        q[e, 2] = mean + 1.12
        q[e, 3] = wp.cos(0.5 * yaw)
        q[e, 6] = wp.sin(0.5 * yaw)
        for j in range(v.shape[1]):
            v[e, j] = 0.0
        for leg in range(4):
            angle = wp.float32(0.7853981634)
            if leg == 1:
                angle = -0.7853981634
            elif leg == 2:
                angle = 2.3561944902
            elif leg == 3:
                angle = -2.3561944902
            px = 2.06 * wp.cos(angle)
            py = 2.06 * wp.sin(angle)
            ground = sample(
                h, x + cs * px - sn * py, y + sn * px + cs * py, hx, hy, spacing
            )
            solution = ik(1.60, 0.0, ground - mean - 1.12 + 0.16 - 0.10)
            for j in range(3):
                a = leg * 3 + j
                q[e, 7 + a] = solution[j]
                ctrl[e, a] = solution[j]
                target[e, a] = solution[j]
                actions[e, a] = 0.0
                previous[e, a] = 0.0
        for j in range(3):
            smooth[e, j] = 0.0
        phase[e] = wp.randf(rng)
        state[e, 3] = float(kind)
        state[e, 4] = float(level)
        state[e, 5] = x
        state[e, 6] = y
        state[e, 7] = yaw
