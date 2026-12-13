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
