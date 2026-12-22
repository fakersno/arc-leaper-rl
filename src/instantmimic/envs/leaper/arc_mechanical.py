"""ARC-inspired mechanical locomotion: closed-loop servo, asymmetric gait, and stability/air-time RL rewards."""

import math

import torch
import warp as wp

from .mechanical import MechanicalLeaperEnv
from .moderate import commands as moderate_commands
from .moderate import steer_commands
from .terrain_kernels import heading, quat, sample


def neutral_pose(stride: float) -> list[float]:
    """Rest joint targets of ``arc_style_gait`` evaluated at zero motion.

    Mirrors the zero-amplitude branch of the gait kernel: feet sit at
    ``radial = 1.62 + 0.08 * stride`` and ``z = -1.0 - 0.09 * stride`` with
    zero yaw, solved by the same analytic two-link inverse kinematics.
    """
    radial = 1.62 + 0.08 * stride
    z = -1.0 - 0.09 * stride
    length = math.hypot(radial, z)
    l1 = math.hypot(0.9, 1.05)
    l2 = math.hypot(0.7, 2.05)
    knee = -math.acos(max(-0.999, min(0.999, (length * length - l1 * l1 - l2 * l2) / (2.0 * l1 * l2))))
    hip = math.atan2(z, radial) - math.atan2(l2 * math.sin(knee), l1 + l2 * math.cos(knee))
    rest = math.atan2(1.05, 0.9)
    pitch = rest - hip
    bend = math.atan2(-2.05, 0.7) - rest - knee
    return [0.0, pitch, bend] * 4


@wp.kernel(enable_backward=False)
def direct_teacher_reward(
    q: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    weight: float,
    rewards: wp.array(dtype=float),
):
    """Imitation-style prior during direct control: reward joints near the IK reference."""
    e = wp.tid()
    if rewards[e] <= -9.0:
        return
    motion = wp.abs(cmd[e, 0]) + wp.abs(cmd[e, 1]) + wp.abs(cmd[e, 2])
    if motion < 0.05:
        return
    total = float(0.0)
    for k in range(12):
        err = q[e, 7 + k] - target[e, k]
        total += wp.exp(-2.5 * err * err)
    rewards[e] += weight * wp.min(motion, 1.0) * total / 12.0


@wp.kernel(enable_backward=False)
def pursuit_commands(
    cmd: wp.array2d(dtype=float), manual: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float), steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int), state: wp.array2d(dtype=float), seed: int,
):
    """Mix short pursuit bursts, hard stops, pivots and running cuts."""
    e = wp.tid()
    if manual[e, 0] > 0.5:
        for j in range(3):
            cmd[e, j] = manual[e, j + 1]
    elif steps[e] % wp.int64(36 + (e % 5) * 12) == wp.int64(0):
        rng = wp.rand_init(seed + 911 * e, counter[0])
        mode = wp.randf(rng)
        speed = wp.where(mode < 0.52, wp.randf(rng, 4.2, 5.8), 2.2)
        if mode > 0.75:
            speed = wp.where(mode > 0.94, -1.8, 0.0)
        limit = wp.where(speed > 3.0, 0.76, wp.where(speed == 0.0, 1.22, 0.94))
        turn = limit * wp.randf(rng, 0.55, 1.0) * wp.where(wp.randf(rng) < 0.5, -1.0, 1.0)
        cmd[e, 0] = speed
        cmd[e, 1] = 0.0
        cmd[e, 2] = wp.where(wp.randf(rng) < 0.43, 0.0, turn)
    for j in range(3):
        rate = wp.where(j == 2, 0.14, 0.32)
        smooth[e, j] += wp.clamp(cmd[e, j] - smooth[e, j], -rate, rate)


@wp.kernel(enable_backward=False)
def pursuit_reward(
    q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float), rewards: wp.array(dtype=float),
):
    e = wp.tid()
    if rewards[e] <= -9.0:
        return
    f = heading(q, e)
    forward = f[0] * v[e, 0] + f[1] * v[e, 1]
    lateral = f[0] * v[e, 1] - f[1] * v[e, 0]
    # Reward response to the raw request even while the gait reference ramps.
    dv = forward - cmd[e, 0]
    dw = v[e, 5] - cmd[e, 2]
    rewards[e] += 2.8 * wp.exp(-0.65 * dv * dv) + 2.1 * wp.exp(-2.4 * dw * dw)
    rewards[e] -= 0.23 * wp.min(lateral * lateral, 4.0)


@wp.kernel(enable_backward=False)
def extension_reward(
    q: wp.array2d(dtype=float),
    target: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    reward: wp.array(dtype=float),
):
    e = wp.tid()
    if reward[e] <= -9.0:
        return
    weight = wp.min(wp.abs(cmd[e, 0]) / 2.0, 1.0)
    for leg in range(4):
        k = leg * 3 + 2
        error = q[e, 7 + k] - target[e, k]
        reward[e] += 0.45 * weight * wp.exp(-6.0 * error * error)


@wp.kernel(enable_backward=False)
def arc_style_gait(
    smooth: wp.array2d(dtype=float),
    phase: wp.array(dtype=float),
    target: wp.array2d(dtype=float),
    swing: wp.array2d(dtype=float),
    dt: float,
    duty_base: float,
    lift_base: float,
    lift_extra: float,
    transition_start: float,
    transition_span: float,
    stride: float,
):
    """Asymmetric mechanical gait with crisp lift-off, planted stance, and idle lock."""
    e = wp.tid()
    speed = wp.abs(smooth[e, 0])
    turn = wp.abs(smooth[e, 2])
    motion = speed + turn
    amp = wp.min(motion * 8.0, 1.0)
    blend = wp.clamp((motion - transition_start) / transition_span, 0.0, 1.0)
    frequency = wp.min(1.05 + 0.30 * speed + 0.45 * turn, 3.65)
    duty = duty_base - 0.18 * blend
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
            # Asymmetric swing: faster initial lift-off, deliberate vertical plant.
            u_skew = wp.pow(wp.max(u, 1.0e-5), 0.72)
            lift = (lift_base + lift_extra * blend) * wp.sin(3.141592654 * u_skew) * amp
        travel = travel * amp
        swing[e, leg] = lift
        fx = 2.06 * wp.cos(angle)
        fy = 2.06 * wp.sin(angle)
        dx = (smooth[e, 0] - smooth[e, 2] * fy) * duty / frequency * travel
        dy = (smooth[e, 1] + smooth[e, 2] * fx) * duty / frequency * travel
        # Increase reach at foot exchange, tuck through mid-swing.
        drive = stride * wp.min(speed / 1.6, 1.0)
        reach_gain = drive * (0.10 + 0.90 * travel * travel - 0.58 * lift)
        r = 1.62 + 0.08 * stride + reach_gain + dx * wp.cos(angle) + dy * wp.sin(angle)
        t = -dx * wp.sin(angle) + dy * wp.cos(angle)
        z = -1.0 - 0.09 * stride + lift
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
def arc_mechanical_reward(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    prev_qvel: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    prev_actions: wp.array2d(dtype=float),
    prev_prev_actions: wp.array2d(dtype=float),
    servo_pos: wp.array2d(dtype=float),
    cmd: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    feet: wp.array2d(dtype=wp.vec3),
    prevfeet: wp.array2d(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    air_time: wp.array2d(dtype=float),
    state: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    dt: float,
    air_time_weight: float,
    impact_weight: float,
    jerk_weight: float,
    action_acc_weight: float,
    bounce_lin_weight: float,
    bounce_ang_weight: float,
    z_acc_weight: float,
    power_weight: float,
    idle_weight: float,
    plant_weight: float,
    planted_speed_weight: float,
    grip_weight: float,
    charge_weight: float,
    stance_weight: float,
    footing_weight: float,
    posture_weight: float,
    cvel: wp.array2d(dtype=wp.spatial_vector),
    com: wp.array2d(dtype=wp.vec3),
    bodies: wp.array(dtype=int),
    swing: wp.array2d(dtype=float),
    rewards: wp.array(dtype=float),
):
    """Literature-grounded mechanical style & chassis stabilization rewards."""
    e = wp.tid()
    if rewards[e] <= -9.0:
        return

    level = wp.clamp(1.0 - state[e, 2] / 0.30, 0.0, 1.0)
    motion = wp.abs(cmd[e, 0]) + wp.abs(cmd[e, 1]) + wp.abs(cmd[e, 2])
    smooth_motion = wp.abs(smooth[e, 0]) + wp.abs(smooth[e, 1]) + wp.abs(smooth[e, 2])

    # 1. Core chassis stabilization (predatory turret poise: low bounce & roll/pitch rock)
    z_acc = (qvel[e, 2] - prev_qvel[e, 2]) / dt
    sway = qvel[e, 3] * qvel[e, 3] + qvel[e, 4] * qvel[e, 4]
    cost = level * (
        bounce_lin_weight * wp.min(qvel[e, 2] * qvel[e, 2], 4.0)
        + z_acc_weight * wp.min(z_acc * z_acc, 25.0)
    ) + bounce_ang_weight * wp.min(sway, 4.0)

    # 2. Second-order action smoothness, joint jerk, and mechanical power
    for j in range(12):
        a_acc = actions[e, j] - 2.0 * prev_actions[e, j] + prev_prev_actions[e, j]
        cost += action_acc_weight * wp.min(a_acc * a_acc, 16.0)
        j_acc = (qvel[e, 6 + j] - prev_qvel[e, 6 + j]) / dt
        cost += jerk_weight * wp.min(j_acc * j_acc, 100.0)
        # PD actuator mechanical power proxy: |(q_target - q) * qvel|
        power = wp.abs((servo_pos[e, j] - qpos[e, 7 + j]) * qvel[e, 6 + j])
        cost += power_weight * wp.min(power, 20.0)

    # 3. Idle stillness lock when commanded to stop
    if motion < 0.05 and smooth_motion < 0.05:
        drift = (
            qvel[e, 0] * qvel[e, 0]
            + qvel[e, 1] * qvel[e, 1]
            + qvel[e, 2] * qvel[e, 2]
            + qvel[e, 3] * qvel[e, 3]
            + qvel[e, 4] * qvel[e, 4]
            + qvel[e, 5] * qvel[e, 5]
        )
        cost += idle_weight * wp.min(drift, 4.0)

    # 4. Feet air-time (Rudin et al. 2022) & terrain-relative touchdown impact
    bonus = float(0.0)
    if stance_weight > 0.0 and motion < 0.05 and smooth_motion < 0.05:
        # Align the four radial axes, allowing independent flexion on uneven ground.
        for leg in range(4):
            axis = qpos[e, 7 + 3 * leg]
            pitch = qpos[e, 8 + 3 * leg] - qpos[e, 8 + 3 * ((leg + 1) % 4)]
            knee = qpos[e, 9 + 3 * leg] - qpos[e, 9 + 3 * ((leg + 1) % 4)]
            bonus += stance_weight * (wp.exp(-65.0 * axis * axis)
                + level * level * wp.exp(-30.0 * (pitch * pitch + knee * knee)))
    sliding = float(0.0)
    supports = float(0.0)
    for leg in range(4):
        p = feet[e, ids[leg]]
        old = prevfeet[e, leg]
        ground = sample(h, p[0], p[1], hx, hy, spacing)
        height = p[2] - ground
        if posture_weight > 0.0:
            # Penalize sustained tucking and joint saturation, not normal swing.
            pitch = qpos[e, 8 + 3 * leg]
            knee = qpos[e, 9 + 3 * leg]
            yaw = qpos[e, 7 + 3 * leg]
            tuck = wp.max(-pitch - 0.42, 0.0)
            spread = wp.max(wp.abs(yaw) - 0.40, 0.0)
            over = wp.max(height - 0.28 - swing[e, leg], 0.0)
            overdue = wp.clamp((air_time[e, leg] - 0.26) * 6.0, 0.0, 1.0)
            bonus -= posture_weight * (
                4.0 * tuck * tuck + 2.0 * spread * spread + 0.08 * knee * knee
                + wp.min(over * over, 0.65) + 0.85 * overdue
            )
        if footing_weight > 0.0:
            # Allow steering and swing, penalize extreme splay and long missed plants.
            axis_error = wp.abs(qpos[e, 7 + 3 * leg])
            allowance = 0.16 + 0.09 * wp.min(wp.abs(cmd[e, 2]), 1.0)
            excess_angle = wp.max(axis_error - allowance, 0.0)
            bonus -= footing_weight * (3.8 * excess_angle * excess_angle + 0.25 * axis_error)
            if motion < 0.05 and smooth_motion < 0.05:
                bonus += footing_weight * wp.exp(-22.0 * wp.max(height - 0.165, 0.0))
            elif air_time[e, leg] > 0.32:
                bonus -= footing_weight * wp.min(4.0 * (air_time[e, leg] - 0.32), 1.0)
        if plant_weight > 0.0:
            # Dense approach signal even when a leg never makes contact.
            gap = wp.max(height - 0.16, 0.0)
            lift = swing[e, leg]
            error = wp.abs(gap - lift * 0.65)
            plant = wp.exp(-7.0 * error) - 0.65 * wp.min(error, 1.0)
            if lift < 0.025 and height < 0.165:
                plant += 0.55
            if air_time[e, leg] > 0.42:
                plant -= 0.6
            bonus += plant_weight * level * plant
            if planted_speed_weight > 0.0:
                # Reward a stationary contact, penalize missing an entire swing cycle.
                twist = cvel[e, bodies[ids[leg]]]
                arm = p - wp.vec3(0.0, 0.0, 0.16) - com[e, 1]
                vel = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), arm)
                speed2 = vel[0] * vel[0] + vel[1] * vel[1]
                if height < 0.165:
                    sliding += wp.min(wp.sqrt(speed2), 2.5)
                    supports += 1.0
                if charge_weight > 0.0:
                    # Match ground speed just before touchdown, including the outside foot on a cut.
                    near = wp.clamp((0.24 - height) / 0.08, 0.0, 1.0)
                    if height < 0.165 or p[2] < old[2]:
                        bonus -= charge_weight * near * wp.min(wp.sqrt(speed2), 3.0) * 0.45
                stable = float(0.0)
                if height < 0.165 and lift < 0.08:
                    stable = wp.exp(-4.0 * speed2)
                if air_time[e, leg] > 0.32:
                    stable -= 1.0 + 1.5 * wp.min(gap, 1.0)
                bonus += planted_speed_weight * level * stable
        if height > 0.175:
            air_time[e, leg] += dt
        else:
            t_air = air_time[e, leg]
            if t_air > 0.0:
                if motion > 0.10:
                    bonus += air_time_weight * wp.clamp(t_air - 0.18, -0.15, 0.24)
                air_time[e, leg] = 0.0
            if old[2] > p[2]:
                v_down = (old[2] - p[2]) / dt
                excess = wp.max(v_down - 0.6, 0.0)
                cost += impact_weight * wp.min(excess * excess, 4.0)

    if grip_weight > 0.0:
        # Penalize mean slip without making it cheaper to balance on one foot.
        drag = sliding / wp.max(supports, 1.0)
        shake = wp.min(sway, 1.5) + 0.007 * wp.min(wp.abs(z_acc), 25.0)
        bonus -= level * grip_weight * (drag + 0.62 * shake)
    if charge_weight > 0.0:
        # Press into the turn while keeping the chassis level. Penalize coasting through a reversal.
        f = heading(qpos, e)
        speed = f[0] * qvel[e, 0] + f[1] * qvel[e, 1]
        err = speed - cmd[e, 0]
        turn = qvel[e, 5] - cmd[e, 2]
        bonus += charge_weight * (wp.exp(-1.7 * err * err) + 1.7 * wp.exp(-8.0 * turn * turn))
        bonus -= charge_weight * wp.min(wp.abs(turn), 1.5)
        if wp.abs(cmd[e, 0]) > 3.0 and supports == 0.0:
            bonus -= charge_weight * 0.35
    rewards[e] += bonus - wp.min(cost, 2.5)


@wp.kernel(enable_backward=False)
def arc_pounce_step(
    qpos: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int),
    pounce_timer: wp.array(dtype=int),
    qfrc_applied: wp.array2d(dtype=float),
    allow_pounce: float,
    seed: int,
):
    """Periodically apply ARC-style forward pounce impulses during training."""
    e = wp.tid()
    for k in range(6):
        qfrc_applied[e, k] = 0.0
    if allow_pounce <= 0.0:
        pounce_timer[e] = 0
        return
    t = pounce_timer[e]
    if t == 0 and steps[e] > wp.int64(30) and steps[e] % wp.int64(180) == wp.int64(45):
        rng = wp.rand_init(seed + e * 257, counter[0])
        if wp.randf(rng) < allow_pounce:
            pounce_timer[e] = 75
            t = 75
    if t > 0:
        # First 6 steps (75 down to 70): explosive forward+upward launch pulse
        if t >= 70:
            step_idx = 75 - t
            u = (float(step_idx) + 0.5) / 6.0
            pulse = 1.0 - wp.cos(6.283185307 * u)
            f = heading(qpos, e)
            qfrc_applied[e, 0] = f[0] * 11500.0 * pulse
            qfrc_applied[e, 1] = f[1] * 11500.0 * pulse
            qfrc_applied[e, 2] = 9600.0 * pulse
        pounce_timer[e] = t - 1


@wp.kernel(enable_backward=False)
def arc_pounce_dones_and_reward(
    qpos: wp.array2d(dtype=float),
    pounce_timer: wp.array(dtype=int),
    allow_high_jump: wp.array(dtype=wp.int32),
    terminated: wp.array(dtype=wp.bool),
    rewards: wp.array(dtype=float),
):
    """Allow high-altitude flight during training pounces and avoid -10 airborne penalty."""
    e = wp.tid()
    if pounce_timer[e] > 0 or allow_high_jump[0] != 0:
        up = wp.quat_rotate(quat(qpos, e), wp.vec3(0.0, 0.0, 1.0))
        if up[2] > 0.15:
            terminated[e] = False
            if rewards[e] <= -9.0:
                rewards[e] = 0.8 * up[2]


@wp.kernel(enable_backward=False)
def arc_reset_kernel(
    mask: wp.array(dtype=wp.bool),
    actions: wp.array2d(dtype=float),
    prev_prev_actions: wp.array2d(dtype=float),
    air_time: wp.array2d(dtype=float),
):
    e = wp.tid()
    if mask[e]:
        for j in range(12):
            prev_prev_actions[e, j] = actions[e, j]
        for leg in range(4):
            air_time[e, leg] = 0.0


@wp.kernel(enable_backward=False)
def randomize_action_gain_kernel(
    mask: wp.array(dtype=wp.bool),
    gain: wp.array2d(dtype=float),
    gain_range: float,
    counter: wp.array(dtype=int),
    seed: int,
):
    """Per-env actuator strength randomization, refreshed on episode reset."""
    e, j = wp.tid()
    if mask[e]:
        rng = wp.rand_init(seed + e * 131 + j * 17, counter[0])
        gain[e, j] = 1.0 + wp.randf(rng, -gain_range, gain_range)


@wp.kernel(enable_backward=False)
def apply_push_disturbance_kernel(
    qvel: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int),
    push_prob: float,
    push_interval: int,
    push_vel_xy: float,
    push_vel_yaw: float,
    seed: int,
):
    """Inject bounded random horizontal/yaw velocity kicks during training."""
    e = wp.tid()
    if push_prob <= 0.0 or push_interval <= 0:
        return
    if steps[e] > wp.int64(20) and steps[e] % wp.int64(push_interval) == wp.int64(0):
        rng = wp.rand_init(seed + e * 409, counter[0])
        if wp.randf(rng) < push_prob:
            qvel[e, 0] += wp.randf(rng, -push_vel_xy, push_vel_xy)
            qvel[e, 1] += wp.randf(rng, -push_vel_xy, push_vel_xy)
            qvel[e, 5] += wp.randf(rng, -push_vel_yaw, push_vel_yaw)


@wp.kernel(enable_backward=False)
def apply_obs_noise_kernel(
    obs: wp.array2d(dtype=float),
    noise_std: float,
    counter: wp.array(dtype=int),
    seed: int,
):
    """Add light Gaussian sensor noise to proprioceptive policy observations (0:63)."""
    e, j = wp.tid()
    rng = wp.rand_init(seed + e * 97 + j * 31, counter[0])
    obs[e, j] += noise_std * wp.randn(rng)


@wp.kernel(enable_backward=False)
def scale_ctrl_gain_kernel(
    ctrl: wp.array2d(dtype=float),
    qpos: wp.array2d(dtype=float),
    gain: wp.array2d(dtype=float),
):
    """Scale actuator position error by per-env strength factor (DR proxy)."""
    e, j = wp.tid()
    q = qpos[e, 7 + j]
    ctrl[e, j] = q + (ctrl[e, j] - q) * gain[e, j]


@wp.kernel(enable_backward=False)
def randomize_friction_kernel(
    mask: wp.array(dtype=wp.bool),
    base_friction: wp.array(dtype=wp.vec3),
    geom_friction: wp.array2d(dtype=wp.vec3),
    friction_range: float,
    counter: wp.array(dtype=int),
    seed: int,
):
    """Randomize per-world sliding friction on episode reset."""
    e, g = wp.tid()
    if mask[e]:
        rng = wp.rand_init(seed + e * 179 + g * 13, counter[0])
        scale = 1.0 + wp.randf(rng, -friction_range, friction_range)
        base = base_friction[g]
        geom_friction[e, g] = wp.vec3(
            wp.max(0.05, base[0] * scale), base[1], base[2]
        )


@wp.kernel(enable_backward=False)
def randomize_mass_kernel(
    mask: wp.array(dtype=wp.bool),
    base_mass: wp.array(dtype=float),
    body_mass: wp.array2d(dtype=float),
    mass_range: float,
    counter: wp.array(dtype=int),
    seed: int,
):
    """Randomize per-world non-world body masses on episode reset."""
    e, b = wp.tid()
    if mask[e] and b > 0:
        rng = wp.rand_init(seed + e * 223 + b * 29, counter[0])
        scale = 1.0 + wp.randf(rng, -mass_range, mass_range)
        body_mass[e, b] = wp.max(0.1, base_mass[b] * scale)


def add_armour_contacts(spec):
    """Self-only armour proxies. Keep the original ground contacts and foot IDs by name."""
    import mujoco

    spec.geom("core_collision").conaffinity |= 4
    for leg in ("fl", "fr", "rl", "rr"):
        # The shoulder is mounted inside the shell. Only the free link can hit it.
        for part, segment, radius in (
            ("upper", [.36, 0., .42, .9, 0., 1.05], .185),
            ("lower", [0., 0., 0., .7, 0., -2.05], .165),
        ):
            spec.body(f"{leg}_{part}").add_geom(
                name=f"{leg}_{part}_armour_guard", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=segment, size=[radius, 0., 0.], mass=0., group=3,
                contype=4, conaffinity=4, friction=[.35, .005, .001],
            )
        # Parent/child contacts are filtered by MuJoCo. Stop the shin folding
        # through the upper link before the two centerlines become parallel.
        spec.joint(f"{leg}_knee").range[1] = .68
    return spec


class ArcMechanicalLeaperEnv(MechanicalLeaperEnv):
    """ARC-inspired mechanical locomotion with closed-loop servo and air-time rewards."""

    _AMP_HISTORY = 24

    def pretrain_fresh_actor(self, agent):
        steps = int(self.cfg.get("stride_fit_steps", 0))
        if steps:
            from .stride_fit import fit_stride
            fit_stride(self, agent, steps)

    terrain_command_kernel = moderate_commands
    gait_kernel = arc_style_gait
    gait_parameters = (0.72, 0.20, 0.12, 0.4, 1.6)

    def _configure_task_sim_spec(self, spec):
        spec = super()._configure_task_sim_spec(spec)
        if self.cfg.get("armour_contacts", False):
            add_armour_contacts(spec)
        return spec

    def _upload_mjw_model(self):
        # Outdoor maps share XML with the legacy policy; widen only this instance.
        if self.cfg.get("predator_stride", 0.0):
            for leg in ("fl", "fr", "rl", "rr"):
                joint = self.model.joint(leg + "_knee")
                joint.range[0] = -1.6
                for i, link in enumerate(self.model.actuator_trnid):
                    if link[0] == joint.id:
                        self.model.actuator_ctrlrange[i, 0] = -1.6
        super()._upload_mjw_model()

    def __init__(self, cfg, *args, **kwargs):
        if cfg.get("cloud", False):
            self.observation_dim = 400
        super().__init__(cfg, *args, **kwargs)
        self.air_time_weight = float(cfg.get("air_time_weight", 1.2))
        self.stride = float(cfg.get("predator_stride", 0.0))
        self.gait_parameters += (self.stride,)
        self.direct_control = bool(cfg.get("direct_control", False))
        self.posture_model = None
        if cfg.get("posture_model"):
            from .posture import posture_net

            if not self.direct_control:
                raise ValueError("A learned posture model requires direct control")
            net = posture_net()
            net.load_state_dict(torch.load(cfg.posture_model, map_location="cpu", weights_only=True))
            self.posture_model = net.to(self.device).eval().requires_grad_(False)
            self.posture_target = torch.zeros_like(self.actions)
            self._posture_target = wp.from_torch(self.posture_target)
            self.posture_scale = float(cfg.get("posture_scale", 0.35))
        self.direct_anneal_start = int(cfg.get("direct_anneal_start", 0))
        self.direct_anneal_steps = max(1, int(cfg.get("direct_anneal_steps", 1)))
        self.direct_scale_from = float(cfg.get("direct_scale_from", self.cfg.action_scale))
        self.direct_scale_to = float(cfg.get("direct_scale_to", 0.80))
        self.direct_teacher_weight = float(cfg.get("direct_teacher_weight", 0.0))
        self.direct_neutral = None
        if self.direct_control:
            self.direct_neutral = wp.from_torch(
                torch.tensor(neutral_pose(self.stride), dtype=torch.float32, device=self.device)
            )
        self.pursuit = bool(cfg.get("pursuit", False))
        if self.pursuit:
            self.terrain_command_kernel = pursuit_commands
        self.action_acc_weight = float(cfg.get("action_acc_weight", 0.012))
        self.bounce_lin_weight = float(cfg.get("bounce_lin_weight", 0.14))
        self.bounce_ang_weight = float(cfg.get("bounce_ang_weight", 0.12))
        self.z_acc_weight = float(cfg.get("z_acc_weight", 0.008))
        self.power_weight = float(cfg.get("power_weight", 0.0015))
        self.idle_weight = float(cfg.get("idle_weight", 0.4))
        self.pounce_prob = float(cfg.get("pounce_prob", 0.0))
        self.push_prob = float(cfg.get("push_prob", 0.0))
        self.push_interval = int(cfg.get("push_interval", 120))
        self.push_vel_xy = float(cfg.get("push_vel_xy", 0.85))
        self.push_vel_yaw = float(cfg.get("push_vel_yaw", 0.40))
        self.action_gain_range = float(cfg.get("action_gain_range", 0.0))
        self.obs_noise_std = float(cfg.get("obs_noise_std", 0.0))
        self.friction_range = float(cfg.get("friction_range", 0.0))
        self.mass_range = float(cfg.get("mass_range", 0.0))
        self.no_phase_obs = bool(cfg.get("no_phase_obs", False))
        self.charge_head = None
        self.rest_feedback = None
        self.support_feedback = None
        if cfg.get("slope_feedback") is not None and self.family == 3:
            self.support_feedback = torch.tensor(list(map(list, cfg.slope_feedback)), device=self.device, dtype=torch.float32)
            if not self.direct_control or self.support_feedback.shape != (8, 3):
                raise ValueError("Expected eight rows of three swing feedback weights")
        if cfg.get("rest_feedback") is not None:
            self.rest_feedback = torch.tensor(list(cfg.rest_feedback), device=self.device, dtype=torch.float32)
            if not self.direct_control or self.rest_feedback.shape != (6,):
                raise ValueError("Expected six rest feedback weights for direct control")
        if cfg.get("charge_head") is not None:
            self.charge_head = torch.tensor(list(map(list, cfg.charge_head)), device=self.device, dtype=torch.float32)
            if not self.direct_control or self.charge_head.shape not in ((8, 24), (8, 48), (9, 48)):
                raise ValueError("Expected eight direct action rows and an optional phase-aware rest row")
        if cfg.get("terrain_heads") and not self.atlas_mode:
            from .extreme_terrain import KINDS

            expert = cfg.terrain_heads.get(KINDS[self.family])
            if expert is not None:
                if not self.direct_control:
                    raise ValueError("Terrain output layers require direct control")
                self.charge_head = torch.tensor(list(map(list, expert.head)), device=self.device, dtype=torch.float32)
                self.support_feedback = torch.tensor(list(map(list, expert.gains)), device=self.device, dtype=torch.float32)
                if self.charge_head.shape != (9, 48) or self.support_feedback.shape != (8, 3):
                    raise ValueError("Invalid terrain output layer dimensions")
        self.amp_weight = float(cfg.get("amp_weight", 0.0))
        self.amp_module = None
        self._amp_prev_feat = None
        self._amp_curr_feat = None
        self._amp_hist = None
        self._amp_hist_valid = None
        self._amp_cursor = None
        # AMP is a training-only shaping signal: skip it in eval / playback inference mode.
        if self.amp_weight > 0.0 and torch.is_grad_enabled():
            from .amp import AMPStyleModule, generate_arc_reference_transitions

            with torch.inference_mode(False), torch.enable_grad():
                self.amp_bank = cfg.get("amp_bank")
                if self.amp_bank:
                    ref = torch.load(self.amp_bank, map_location="cpu", weights_only=True)
                    if cfg.get("amp_reflect", False):
                        from .amp import reflect_bank
                        ref = torch.cat([ref, reflect_bank(ref)], dim=1)
                    if ref.ndim != 3:
                        raise ValueError("Expected grouped physical AMP bank")
                else:
                    ref = generate_arc_reference_transitions(
                        num_samples=4096,
                        dt=float(self.step_dt),
                        stride=self.stride,
                        device=str(self.device),
                        seed=int(self.cfg.seed),
                    )
                self.amp_module = AMPStyleModule(ref, device=str(self.device))
                if not self.amp_bank:
                    neg = ref + 0.35 * torch.randn_like(ref)
                    for _ in range(60):
                        self.amp_module.update(neg, batch_size=256)
            width = ref.shape[-1] // 2
            self._amp_prev_feat = torch.zeros((self.num_envs, width), device=self.device)
            self._amp_curr_feat = torch.zeros_like(self._amp_prev_feat)
            # Ring of the last 24 rollout transitions per env (CUDA-graph safe).
            self._amp_hist = torch.zeros(
                (self._AMP_HISTORY, self.num_envs, 2 * width), device=self.device
            )
            self._amp_hist_valid = torch.zeros(
                (self._AMP_HISTORY, self.num_envs),
                dtype=torch.bool,
                device=self.device,
            )
            self._amp_cursor = torch.zeros(
                (), dtype=torch.long, device=self.device
            )
            self._amp_just_reset = torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        self.action_gain = torch.ones((self.num_envs, 12), device=self.device)
        self._action_gain = wp.from_torch(self.action_gain)
        self._base_friction = None
        self._base_mass = None
        if self.friction_range > 0.0:
            base_f = wp.to_torch(self.mjw_model.geom_friction)[0].clone()
            self._base_friction = wp.from_torch(base_f, dtype=wp.vec3)
            expanded_f = base_f.unsqueeze(0).expand(self.num_envs, -1, 3).contiguous()
            self.mjw_model.geom_friction = wp.from_torch(expanded_f, dtype=wp.vec3)
        if self.mass_range > 0.0:
            base_m = wp.to_torch(self.mjw_model.body_mass)[0].clone()
            self._base_mass = wp.from_torch(base_m)
            expanded_m = base_m.unsqueeze(0).expand(self.num_envs, -1).contiguous()
            self.mjw_model.body_mass = wp.from_torch(expanded_m)
        self.prev_previous_actions = torch.zeros_like(self.actions)
        self.feet_air_time = torch.zeros((self.num_envs, 4), device=self.device)
        self.foot_load_reward = None
        if cfg.get("foot_load_weight", 0.0) > 0:
            from .foot_load import FootLoadReward
            self.foot_load_reward = FootLoadReward(self, float(cfg.foot_load_weight))
        self.pounce_timer = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )
        self._prev_prev_actions = wp.from_torch(self.prev_previous_actions)
        self._feet_air_time = wp.from_torch(self.feet_air_time)
        self._pounce_timer = wp.from_torch(self.pounce_timer)

        self.cloud_cache = None
        self.cloud_obbs = None
        self.cloud_spheres = None
        if cfg.get("cloud", False) or cfg.get("display_cloud", False):
            import mujoco

            from .cloud import extract_scene_obbs

            bounds = []
            has_rotated_box = False
            for i in range(self.model.ngeom):
                geom = self.model.geom(i)
                if (
                    geom.bodyid[0]
                    or geom.type[0] != mujoco.mjtGeom.mjGEOM_BOX
                    or not geom.contype[0]
                ):
                    continue
                if any(geom.quat[1:]):
                    has_rotated_box = True
                else:
                    bounds.append([*(geom.pos - geom.size), *(geom.pos + geom.size)])
            if has_rotated_box or cfg.get("cloud_3d", False):
                self.cloud_obbs = torch.as_tensor(
                    extract_scene_obbs(self.model), device=self.device, dtype=torch.float32
                )
                self.cloud_spheres = torch.zeros(
                    (int(cfg.get("cloud_sphere_capacity", 16)), 4),
                    device=self.device,
                    dtype=torch.float32,
                )
            self.cloud_boxes = torch.tensor(
                bounds, device=self.device, dtype=torch.float32
            ).reshape(-1, 6)
            if cfg.get("indoor_training", False):
                self.atlas_mode = 0
                ids = torch.arange(self.num_envs, device=self.device)
                self.spawn[:, 0] = 1
                self.spawn[:, 1] = -9 + (ids % 38)
                self.spawn[:, 2] = (ids % 7 - 3) * 0.22
                self.spawn[:, 3] = (ids % 11 - 5) * 0.05
                if cfg.get("navigation_training", False):
                    # Keep the reset footprint clear of the central pallet.
                    self.spawn[:, 1] = -9 + (ids % 30)
                    self.spawn[:, 3] = (ids % 13 - 6) * 0.08
            self.cloud_cache = torch.zeros((self.num_envs, 512, 4), device=self.device)

    def set_cloud_spheres(self, spheres=None) -> None:
        """Update dynamic sphere obstacles (M, 4: cx, cy, cz, radius) in place.

        Rows past M (or all rows when ``spheres is None``) are zeroed; the
        raycast kernel ignores radius <= 0, so the tensor shape stays fixed
        for CUDA graph playback.
        """
        if self.cloud_spheres is None:
            raise RuntimeError("Dynamic spheres require cloud_3d / rotated-box lidar")
        self.cloud_spheres.zero_()
        if spheres is None:
            return
        rows = torch.as_tensor(spheres, device=self.device, dtype=torch.float32)
        rows = rows.reshape(-1, 4)
        if rows.shape[0] > self.cloud_spheres.shape[0]:
            raise ValueError(
                f"Too many spheres ({rows.shape[0]}); capacity is {self.cloud_spheres.shape[0]}"
            )
        if rows.shape[0]:
            self.cloud_spheres[: rows.shape[0]].copy_(rows)

    def _get_observations(self):
        result = super()._get_observations()
        if self.cloud_cache is not None:
            from .cloud import project, scan, scan_3d

            args = [self.mjw_data.qpos, wp.from_torch(self.episode_length_buf)]
            cache = wp.from_torch(self.cloud_cache)
            if self.cloud_obbs is not None:
                wp.launch(
                    scan_3d,
                    (self.num_envs, 32),
                    inputs=args
                    + [
                        self._heights,
                        self.half_x,
                        self.half_y,
                        self.spacing,
                        wp.from_torch(self.cloud_obbs),
                        wp.from_torch(self.cloud_spheres),
                        cache,
                    ],
                )
            else:
                wp.launch(
                    scan,
                    (self.num_envs, 32),
                    inputs=args
                    + [
                        self._heights,
                        self.half_x,
                        self.half_y,
                        self.spacing,
                        wp.from_torch(self.cloud_boxes),
                        cache,
                    ],
                )
            if self.cfg.get("cloud", False):
                wp.launch(
                    project,
                    (self.num_envs, 64),
                    inputs=[self.mjw_data.qpos, cache, wp.from_torch(result["policy"])],
                )
        if self.obs_noise_std > 0.0:
            wp.launch(
                apply_obs_noise_kernel,
                (self.num_envs, 63),
                inputs=[
                    wp.from_torch(result["policy"]),
                    self.obs_noise_std,
                    wp.from_torch(self.common_step_counter),
                    int(self.cfg.seed) + 7919,
                ],
            )
        if self.no_phase_obs:
            result["policy"][:, 49:51] = 0.0
        return result

    def _apply_action(self):
        super()._apply_action()
        if self.action_gain_range > 0.0:
            wp.launch(
                scale_ctrl_gain_kernel,
                (self.num_envs, 12),
                inputs=[self.mjw_data.ctrl, self.mjw_data.qpos, self._action_gain],
            )

    def _pre_physics_step(self, actions):
        self.prev_previous_actions.copy_(self.previous_actions)
        if self.push_prob > 0.0:
            wp.launch(
                apply_push_disturbance_kernel,
                self.num_envs,
                inputs=[
                    self.mjw_data.qvel,
                    wp.from_torch(self.episode_length_buf),
                    wp.from_torch(self.common_step_counter),
                    self.push_prob,
                    self.push_interval,
                    self.push_vel_xy,
                    self.push_vel_yaw,
                    int(self.cfg.seed) + 3571,
                ],
            )
        if self.pounce_prob > 0.0:
            wp.launch(
                arc_pounce_step,
                self.num_envs,
                inputs=[
                    self.mjw_data.qpos,
                    wp.from_torch(self.episode_length_buf),
                    wp.from_torch(self.common_step_counter),
                    self._pounce_timer,
                    self.mjw_data.qfrc_applied,
                    self.pounce_prob,
                    int(self.cfg.seed),
                ],
            )
        if self.charge_head is not None:
            actions = apply_charge_head(
                actions, self.commands, self.charge_head,
                self.obs_buf["policy"][:, 49:51], self.smooth_commands,
            )
        if self.rest_feedback is not None:
            actions = apply_rest_feedback(actions, self.obs_buf["policy"], self.commands,
                                          self.smooth_commands, self.rest_feedback)
        if self.support_feedback is not None:
            weights = interpolate_charge_rows(self.commands, self.support_feedback)
            actions = apply_support_feedback(actions, self.commands, self.feet_air_time, weights)
        super()._pre_physics_step(actions)
        if self.posture_model is not None:
            from .posture import posture_inputs

            features = posture_inputs(self.phase, wp.to_torch(self._gait_source),
                                      self.obs_buf["policy"][:, 63:144])
            self.posture_target.copy_(self.posture_model(features))

    def _get_rewards(self):
        # Skip MechanicalLeaperEnv.touchdown_cost (which had world-Z bug) and call NaturalLeaperEnv directly.
        reward = super(MechanicalLeaperEnv, self)._get_rewards()
        wp.launch(
            arc_mechanical_reward,
            self.num_envs,
            inputs=[
                self.mjw_data.qpos,
                self.mjw_data.qvel,
                wp.from_torch(self.previous_qvel),
                self._actions,
                self._previous,
                self._prev_prev_actions,
                self._servo_pos,
                self._cmd,
                self._smooth,
                self.mjw_data.geom_xpos,
                self._previous_feet,
                self._foot_ids,
                self._feet_air_time,
                self._terrain_state,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
                float(self.step_dt),
                self.air_time_weight,
                self.impact_weight,
                self.jerk_weight,
                self.action_acc_weight,
                self.bounce_lin_weight,
                self.bounce_ang_weight,
                self.z_acc_weight,
                self.power_weight,
                self.idle_weight,
                float(self.cfg.get("plant_weight", 0.0)),
                float(self.cfg.get("planted_speed_weight", 0.0)),
                float(self.cfg.get("grip_weight", 0.0)),
                float(self.cfg.get("charge_weight", 0.0)),
                float(self.cfg.get("stance_weight", 0.0)),
                float(self.cfg.get("footing_weight", 0.0)),
                float(self.cfg.get("posture_weight", 0.0)),
                self.mjw_data.cvel,
                self.mjw_data.subtree_com,
                self.mjw_model.geom_bodyid,
                self._swing,
                wp.from_torch(reward),
            ],
        )
        if self.foot_load_reward is not None:
            self.foot_load_reward.add(self, reward)
        if self.stride:
            wp.launch(
                extension_reward,
                self.num_envs,
                inputs=[
                    self.mjw_data.qpos,
                    self._target,
                    self._smooth,
                    wp.from_torch(reward),
                ],
            )
        self.previous_qvel.copy_(self.qvel)
        if self.direct_teacher_weight > 0.0:
            wp.launch(
                direct_teacher_reward,
                self.num_envs,
                inputs=[
                    self.mjw_data.qpos,
                    self._target,
                    self._cmd,
                    float(self.direct_teacher_weight),
                    wp.from_torch(reward),
                ],
            )
        if self.pursuit:
            wp.launch(
                pursuit_reward,
                self.num_envs,
                inputs=[
                    self.mjw_data.qpos,
                    self.mjw_data.qvel,
                    self._cmd,
                    wp.from_torch(reward),
                ],
            )
        if self.pounce_prob > 0.0:
            wp.launch(
                arc_pounce_dones_and_reward,
                self.num_envs,
                inputs=[
                    self.mjw_data.qpos,
                    self._pounce_timer,
                    self._allow_high_jump,
                    wp.from_torch(self.reset_terminated),
                    wp.from_torch(reward),
                ],
            )
        if self.amp_module is not None:
            from .amp import extract_amp_features, physical_features

            feat = physical_features(self) if self.amp_bank else extract_amp_features(self.qpos, self.qvel)
            self._amp_curr_feat.copy_(feat)
            # Mask transitions that start right after a reset or end at one.
            amp_mask = self._amp_just_reset | self.reset_buf
            if self.amp_bank:
                # No flat-ground prior for pounces, pivots or command transitions.
                amp_mask |= self._amp_prev_feat[:, -1] != feat[:, -1]
                amp_mask |= self.pounce_timer > 0
                amp_mask |= (self.commands[:, 0].abs() < 0.4) & (self.commands[:, 2].abs() > 0.1)
            amp_r = self.amp_module.compute_reward(
                self._amp_prev_feat, self._amp_curr_feat
            )
            amp_r.masked_fill_(amp_mask, 0.0)
            reward.add_(self.amp_weight * amp_r)
            # Ring the transition for host-side discriminator updates.
            trans = torch.cat([self._amp_prev_feat, self._amp_curr_feat], dim=-1)
            slot = self._amp_cursor.view(1)
            self._amp_hist.index_copy_(0, slot, trans.unsqueeze(0))
            self._amp_hist_valid.index_copy_(0, slot, (~amp_mask).unsqueeze(0))
            self._amp_cursor.add_(1).remainder_(self._AMP_HISTORY)
            self._amp_prev_feat.copy_(self._amp_curr_feat)
            self._amp_just_reset.zero_()
        return reward

    def update_amp_discriminator(
        self, batch_size: int = 512, updates: int = 8
    ) -> dict[str, float] | None:
        """Online AMP update outside CUDA graph capture (called once per rollout)."""
        if self.amp_module is None:
            return None
        transitions = self._amp_hist[self._amp_hist_valid].detach()
        if transitions.shape[0] == 0:
            return None
        metrics = None
        for _ in range(updates):
            metrics = self.amp_module.update(transitions, batch_size=batch_size)
        return metrics

    def _get_dones(self):
        terminated, truncated = super()._get_dones()
        if self.amp_module is not None:
            self._amp_just_reset |= terminated | truncated
        if self.pounce_prob > 0.0:
            wp.launch(
                arc_pounce_dones_and_reward,
                self.num_envs,
                inputs=[
                    self.mjw_data.qpos,
                    self._pounce_timer,
                    self._allow_high_jump,
                    wp.from_torch(terminated),
                    wp.from_torch(self.reward_buf),
                ],
            )
        return terminated, truncated

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        if self.foot_load_reward is not None:
            self.foot_load_reward.age.masked_fill_(reset_mask[:, None], 0.0)
        if self.cloud_cache is not None:
            self.cloud_cache.masked_fill_(reset_mask[:, None, None], 0)
        if self.amp_module is not None:
            self._amp_just_reset |= reset_mask
        if self.pounce_prob > 0.0:
            self.pounce_timer.masked_fill_(reset_mask, 0)
            wp.to_torch(self.mjw_data.qfrc_applied)[reset_mask] = 0.0
        if self.action_gain_range > 0.0:
            wp.launch(
                randomize_action_gain_kernel,
                (self.num_envs, 12),
                inputs=[
                    wp.from_torch(reset_mask),
                    self._action_gain,
                    self.action_gain_range,
                    wp.from_torch(self.common_step_counter),
                    int(self.cfg.seed) + 1237,
                ],
            )
        if self.friction_range > 0.0:
            wp.launch(
                randomize_friction_kernel,
                (self.num_envs, self.model.ngeom),
                inputs=[
                    wp.from_torch(reset_mask),
                    self._base_friction,
                    self.mjw_model.geom_friction,
                    self.friction_range,
                    wp.from_torch(self.common_step_counter),
                    int(self.cfg.seed) + 2111,
                ],
            )
        if self.mass_range > 0.0:
            wp.launch(
                randomize_mass_kernel,
                (self.num_envs, self.model.nbody),
                inputs=[
                    wp.from_torch(reset_mask),
                    self._base_mass,
                    self.mjw_model.body_mass,
                    self.mass_range,
                    wp.from_torch(self.common_step_counter),
                    int(self.cfg.seed) + 4229,
                ],
            )
        wp.launch(
            arc_reset_kernel,
            self.num_envs,
            inputs=[
                wp.from_torch(reset_mask),
                self._actions,
                self._prev_prev_actions,
                self._feet_air_time,
            ],
        )


class ArcMechanicalTurnEnv(ArcMechanicalLeaperEnv):
    """Turn-heavy command sampling for ARC mechanical locomotion."""

    terrain_command_kernel = steer_commands


def apply_support_feedback(actions, commands, air_time, weights):
    """Shared joint response to a long flight, trained from contact-force rollouts."""
    active = commands.abs().sum(1, keepdim=True).clamp(0, 1)
    flight = ((air_time - 0.18) * 4).clamp(0, 1) * active
    gain, pitch, bend = weights.reshape(-1, 3).split(1, dim=1)
    yaw = gain * actions[:, ::3]
    delta = torch.stack((yaw, pitch.expand_as(yaw), bend.expand_as(yaw)), dim=2)
    return actions + (flight[:, :, None] * delta).flatten(1)


def apply_rest_feedback(actions, obs, cmd, smooth, weights):
    """Shared learned pitch/knee response to the height scan and body tilt at rest."""
    # Extreme terrain scan samples at x=1,-2 and y=+/-1.5 in heading coordinates.
    z = torch.stack([obs[:, 96], obs[:, 92], obs[:, 69], obs[:, 65]], 1)
    z = (z - z.mean(1, keepdim=True)).clamp(-0.85, 0.85)
    gx, gy = obs[:, 7], obs[:, 8]
    tilt = torch.stack([gx+gy, gx-gy, -gx+gy, -gx-gy], 1)
    features = torch.stack([z, tilt, z.abs()], 2)
    correction = features @ weights.reshape(-1, 3, 2)
    motion = torch.maximum(cmd.abs().sum(1), smooth.abs().sum(1))
    correction = correction.clamp(-0.4, 0.4) * (1 - motion / 0.65).clamp(0, 1)[:, None, None]
    return actions + torch.nn.functional.pad(correction, (1, 0)).flatten(1)


def interpolate_charge_rows(commands, head):
    """Interpolate the learned output layers on speed and signed turn rate."""
    speed, yaw = commands[:, :1], commands[:, 2:3]
    sprint, left, right, walk, walk_left, walk_right, idle, back = head[:8].unbind()
    slow = torch.lerp(walk, torch.where(yaw > 0, walk_left, walk_right),
                      (yaw.abs() / 0.90).clamp_max(1))
    fast = torch.lerp(sprint, torch.where(yaw > 0, left, right),
                      (yaw.abs() / 0.72).clamp_max(1))
    moving = torch.lerp(slow, fast, ((speed - 2.2) / 2.15).clamp(0, 1))
    forward = torch.lerp(idle, moving, (speed / 2.2).clamp(0, 1))
    return torch.lerp(forward, back, (-speed / 1.8).clamp(0, 1))


def apply_charge_head(actions, commands, head, clock=None, smooth=None):
    coeff = interpolate_charge_rows(commands, head)
    if head.shape[0] == 9:
        # Keep the original braking and pivot responses until the command settles.
        motion = commands.abs().sum(1, keepdim=True)
        if smooth is not None:
            motion = torch.maximum(motion, smooth.abs().sum(1, keepdim=True))
        coeff = torch.lerp(coeff, head[8], (1 - motion / 0.65).clamp(0, 1))
    gain, bias = coeff[:, :24].chunk(2,1)
    result = actions * (1.0 + gain) + bias
    if coeff.shape[1] == 48:
        result = result + (clock[:, :1]*coeff[:,24:36]+clock[:,1:]*coeff[:,36:48])
    return result
