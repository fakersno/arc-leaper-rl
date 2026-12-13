"""Long traversal training with physical joint-space velocity feedback."""

import warp as wp

from .natural import NaturalLeaperEnv


@wp.kernel(enable_backward=False)
def commands(
    command: wp.array2d(dtype=float),
    manual: wp.array2d(dtype=float),
    smooth: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    counter: wp.array(dtype=int),
    state: wp.array2d(dtype=float),
    seed: int,
):
    e = wp.tid()
    if manual[e, 0] > 0.5:
        for j in range(3):
            command[e, j] = manual[e, j + 1]
    elif steps[e] % wp.int64(180 + (e % 3) * 30) == wp.int64(0):
        rng = wp.rand_init(seed + e * 131, counter[0])
        mode = wp.randf(rng)
        for j in range(3):
            command[e, j] = 0.0
        if mode > 0.12:
            command[e, 0] = wp.where(wp.randf(rng) > 0.45, 3.5, 1.5)
            if mode > 0.94:
                command[e, 0] = -1.5
            if wp.randf(rng) > 0.65:
                command[e, 2] = wp.randf(rng, -0.45, 0.45)
        elif mode > 0.08:
            command[e, 2] = wp.randf(rng, -1.0, 1.0)
    for j in range(3):
        rate = wp.where(j == 2, 0.12, 0.15)
        smooth[e, j] += wp.clamp(command[e, j] - smooth[e, j], -rate, rate)


class ModerateLeaperEnv(NaturalLeaperEnv):
    terrain_command_kernel = commands
    gait_parameters = (1.65, 1.7)


class EasyLeaperEnv(ModerateLeaperEnv):
    gait_parameters = (0.8, 1.3)
