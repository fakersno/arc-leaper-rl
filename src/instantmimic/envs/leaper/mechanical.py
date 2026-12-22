"""Mechanical-feel locomotion: servo inertia, stomping gait and impact costs.

The observation and actuator contract are unchanged from the terrain tasks, so
policies warm-start from the existing checkpoints.  Three independent layers:

* ``servo_step``      per-substep second-order actuator tracking with velocity
                      and acceleration limits (replaces the direct position write)
* ``style_gait``      phase gait with configurable duty factor and lift profile
* ``touchdown_cost``  joint acceleration, vertical bounce and landing impact
"""

import torch
import warp as wp

from .kernels import apply_annealed_kernel, apply_kernel
from .moderate import steer_commands
from .natural import NaturalLeaperEnv


@wp.kernel(enable_backward=False)
def servo_step(
    desired: wp.array2d(dtype=float),
    pos: wp.array2d(dtype=float),
    vel: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
    lag: float,
    mass_ratio: float,
    max_vel: float,
    max_acc: float,
    dt: float,
):
    """Critically damped second-order servo toward ``desired``.

    ``lag`` is the time constant in seconds; ``mass_ratio`` scales the
    effective inertia (larger = more sluggish acceleration phase).  The output
    is rate-limited to ``max_vel`` rad/s and ``max_acc`` rad/s^2.
    """
    e, a = wp.tid()
    omega = 1.0 / wp.max(lag * wp.sqrt(mass_ratio), 1.0e-4)
    acc = omega * omega * (desired[e, a] - pos[e, a]) - 2.0 * omega * vel[e, a]
    acc = wp.clamp(acc, -max_acc, max_acc)
    v = wp.clamp(vel[e, a] + acc * dt, -max_vel, max_vel)
    p = pos[e, a] + v * dt
    vel[e, a] = v
    pos[e, a] = p
    out[e, a] = p


@wp.kernel(enable_backward=False)
def servo_observation(
    pos: wp.array2d(dtype=float),
    obs: wp.array2d(dtype=float),
):
    """Replace reference-target observations 51:63 with actual servo positions.

    The policy then observes the actuator state it is fighting, so it can
    pre-compensate lag without changing the observation layout.
    """
    e = wp.tid()
    for k in range(12):
        obs[e, 51 + k] = pos[e, k]


@wp.kernel(enable_backward=False)
def servo_reset(
    mask: wp.array(dtype=wp.bool),
    target: wp.array2d(dtype=float),
    pos: wp.array2d(dtype=float),
    vel: wp.array2d(dtype=float),
):
    e, a = wp.tid()
    if mask[e]:
        pos[e, a] = target[e, a]
        vel[e, a] = 0.0


@wp.kernel(enable_backward=False)
def style_gait(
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
):
    """Phase gait with a speed-dependent duty factor and lift profile.

    Matches the reference IK layout of the extreme tasks: four legs at
    45/135/225/315 degrees, stance travel linear, swing with a sine lift.
    """
    e = wp.tid()
    speed = wp.abs(smooth[e, 0])
    turn = wp.abs(smooth[e, 2])
    motion = speed + turn
    amp = wp.min(motion * 8.0, 1.0)
    blend = wp.clamp((motion - transition_start) / transition_span, 0.0, 1.0)
    frequency = wp.min(1.1 + 0.28 * speed + 0.4 * turn, 3.65)
    duty = duty_base - 0.20 * blend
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
            lift = (lift_base + lift_extra * blend) * wp.sin(3.141592654 * u) * amp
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
def touchdown_cost(
    feet: wp.array2d(dtype=wp.vec3),
    prevfeet: wp.array2d(dtype=wp.vec3),
    qvel: wp.array2d(dtype=float),
    prevqvel: wp.array2d(dtype=float),
    ids: wp.array(dtype=int),
    dt: float,
    impact_weight: float,
    jerk_weight: float,
    bounce_weight: float,
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    if rewards[e] > -9.0:
        cost = bounce_weight * wp.min(qvel[e, 2] * qvel[e, 2], 4.0)
        for j in range(12):
            acc = (qvel[e, 6 + j] - prevqvel[e, 6 + j]) / dt
            cost += jerk_weight * wp.min(acc * acc, 100.0)
        for leg in range(4):
            p = feet[e, ids[leg]]
            old = prevfeet[e, leg]
            if p[2] < 0.20 and old[2] > p[2]:
                speed = (old[2] - p[2]) / dt
                cost += impact_weight * wp.min(speed * speed, 4.0)
        rewards[e] -= wp.min(cost, 2.0)


class MechanicalLeaperEnv(NaturalLeaperEnv):
    """Natural terrain task with a physical servo, stomping gait and feel costs."""

    gait_kernel = style_gait
    gait_parameters = (0.75, 0.32, 0.08, 0.4, 1.6)

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.servo_lag = float(cfg.get("servo_lag", 0.030))
        self.servo_mass_ratio = float(cfg.get("servo_mass_ratio", 1.0))
        self.servo_max_vel = float(cfg.get("servo_max_vel", 40.0))
        self.servo_max_acc = float(cfg.get("servo_max_acc", 120.0))
        self.gait_parameters = (
            float(cfg.get("gait_duty_base", 0.75)),
            float(cfg.get("gait_lift_base", 0.32)),
            float(cfg.get("gait_lift_extra", 0.08)),
            float(cfg.get("gait_transition_start", 0.4)),
            float(cfg.get("gait_transition_span", 1.6)),
        )
        self.impact_weight = float(cfg.get("impact_weight", 0.0))
        self.jerk_weight = float(cfg.get("jerk_weight", 0.0))
        self.bounce_weight = float(cfg.get("bounce_weight", 0.0))
        self.servo_observe = bool(cfg.get("servo_observe", False))
        self.servo_pos = torch.zeros_like(self.actions)
        self.servo_vel = torch.zeros_like(self.actions)
        self._servo_pos = wp.from_torch(self.servo_pos)
        self._servo_vel = wp.from_torch(self.servo_vel)
        self._servo_desired = wp.from_torch(torch.zeros_like(self.actions))
        self.previous_qvel = torch.zeros_like(self.qvel)

    def _apply_action(self):
        if getattr(self, "posture_model", None) is not None:
            # Both inputs are network outputs. The IK teacher only supplies rewards.
            wp.launch(
                apply_kernel, (self.num_envs, 12),
                inputs=[self._actions, self._posture_target, self._servo_desired, self.posture_scale],
            )
        elif getattr(self, "direct_control", False):
            wp.launch(
                apply_annealed_kernel,
                (self.num_envs, 12),
                inputs=[
                    self._actions,
                    self._target,
                    self.direct_neutral,
                    self._servo_desired,
                    wp.from_torch(self.common_step_counter),
                    self.direct_anneal_start,
                    self.direct_anneal_steps,
                    self.direct_scale_from,
                    self.direct_scale_to,
                ],
            )
        else:
            wp.launch(
                apply_kernel,
                (self.num_envs, 12),
                inputs=[
                    self._actions,
                    self._target,
                    self._servo_desired,
                    float(self.cfg.action_scale),
                ],
            )
        wp.launch(
            servo_step,
            (self.num_envs, 12),
            inputs=[
                self._servo_desired,
                self._servo_pos,
                self._servo_vel,
                self.mjw_data.ctrl,
                self.servo_lag,
                self.servo_mass_ratio,
                self.servo_max_vel,
                self.servo_max_acc,
                float(self.physics_dt),
            ],
        )

    def _get_observations(self):
        result = super()._get_observations()
        if self.servo_observe:
            wp.launch(
                servo_observation,
                self.num_envs,
                inputs=[self._servo_pos, wp.from_torch(result["policy"])],
            )
        return result

    def _get_rewards(self):
        reward = super()._get_rewards()
        if self.impact_weight or self.jerk_weight or self.bounce_weight:
            wp.launch(
                touchdown_cost,
                self.num_envs,
                inputs=[
                    self.mjw_data.geom_xpos,
                    self._previous_feet,
                    self.mjw_data.qvel,
                    wp.from_torch(self.previous_qvel),
                    self._foot_ids,
                    float(self.step_dt),
                    self.impact_weight,
                    self.jerk_weight,
                    self.bounce_weight,
                    wp.from_torch(reward),
                ],
            )
        self.previous_qvel.copy_(self.qvel)
        return reward

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        wp.launch(
            servo_reset,
            (self.num_envs, 12),
            inputs=[
                wp.from_torch(reset_mask),
                self._target,
                self._servo_pos,
                self._servo_vel,
            ],
        )


class MechanicalTurnEnv(MechanicalLeaperEnv):
    """Same actuator and gait, trained with turn-heavy command sampling."""

    terrain_command_kernel = steer_commands
