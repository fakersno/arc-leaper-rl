"""Fine-tune V4 without changing its observation or actuator contract."""

import warp as wp

from .extreme_v3 import ExtremeSlopeFeedbackLeaperEnv
from .terrain_kernels import sample


@wp.kernel(enable_backward=False)
def motion_cost(
    v: wp.array2d(dtype=float),
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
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
    if rewards[e] > -9.0:
        # Avoid penalizing vertical travel on stairs or steep ground.
        level = wp.clamp(1.0 - state[e, 2] / 0.30, 0.0, 1.0)
        cost = 0.16 * level * wp.min(v[e, 2] * v[e, 2], 4.0)
        for j in range(12):
            delta = actions[e, j] - previous[e, j]
            cost += 0.016 * delta * delta
        for leg in range(4):
            p = feet[e, ids[leg]]
            height = p[2] - sample(h, p[0], p[1], hx, hy, spacing)
            old = prevfeet[e, leg]
            last_height = old[2] - sample(h, old[0], old[1], hx, hy, spacing)
            # Both samples must be near the ground to exclude swing and touchdown.
            if height < 0.18 and last_height < 0.18:
                velocity = (p - old) / dt
                speed2 = velocity[0] * velocity[0] + velocity[1] * velocity[1]
                cost += 0.06 * wp.min(speed2, 4.0)
        rewards[e] -= wp.min(cost, 2.0)


class NaturalLeaperEnv(ExtremeSlopeFeedbackLeaperEnv):
    def _get_rewards(self):
        reward = super()._get_rewards()
        if self.cfg.get("contact_cost", False) or self.cfg.get("mechanical_support_cost", False):
            data = self.mjw_data
            wp.launch(
                support_cost,
                self.num_envs,
                inputs=[
                    data.qvel,
                    data.cvel,
                    data.subtree_com,
                    data.geom_xpos,
                    self._foot_ids,
                    self.mjw_model.geom_bodyid,
                    self._terrain_state,
                    self._heights,
                    self.half_x,
                    self.half_y,
                    self.spacing,
                    self._actions,
                    self._previous,
                    float(self.cfg.get("support_slip_weight", 0.24)),
                    float(self.cfg.get("support_slip_cap", 2.0)),
                    wp.from_torch(reward),
                ],
            )
            return reward
        wp.launch(
            motion_cost,
            self.num_envs,
            inputs=[
                self.mjw_data.qvel,
                self._actions,
                self._previous,
                self.mjw_data.geom_xpos,
                self._foot_ids,
                self._previous_feet,
                self._terrain_state,
                self._heights,
                self.half_x,
                self.half_y,
                self.spacing,
                float(self.step_dt),
                wp.from_torch(reward),
            ],
        )
        return reward


@wp.kernel(enable_backward=False)
def support_cost(
    v: wp.array2d(dtype=float),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    com: wp.array2d(dtype=wp.vec3),
    feet: wp.array2d(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    bodies: wp.array(dtype=int),
    state: wp.array2d(dtype=float),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    actions: wp.array2d(dtype=float),
    previous: wp.array2d(dtype=float),
    slip_weight: float,
    slip_cap: float,
    rewards: wp.array(dtype=float),
):
    e = wp.tid()
    if rewards[e] > -9.0:
        level = wp.clamp(1.0 - state[e, 2] / 0.30, 0.0, 1.0)
        sway = v[e, 3] * v[e, 3] + v[e, 4] * v[e, 4]
        cost = level * (
            0.28 * wp.min(v[e, 2] * v[e, 2], 4.0) + 0.10 * wp.min(sway, 4.0)
        )
        for j in range(12):
            delta = actions[e, j] - previous[e, j]
            cost += 0.02 * delta * delta
        for leg in range(4):
            geom = ids[leg]
            p = feet[e, geom]
            # Approximate the 16 cm sphere contact on locally level ground.
            ground = sample(h, p[0], p[1], hx, hy, spacing)
            if p[2] - ground < 0.165:
                twist = cvel[e, bodies[geom]]
                arm = p - wp.vec3(0.0, 0.0, 0.16) - com[e, 1]
                vel = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), arm)
                speed2 = vel[0] * vel[0] + vel[1] * vel[1]
                cost += slip_weight * level * wp.min(speed2, slip_cap)
        rewards[e] -= wp.min(cost, 2.0)
