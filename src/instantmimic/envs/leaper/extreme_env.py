from . import extreme_kernels as k
from .terrain_env import TerrainLeaperEnv


class ExtremeLeaperEnv(TerrainLeaperEnv):
    family_count = 9
    patch_size = 64.0
    terrain_command_kernel = k.command_kernel
    gait_kernel = k.gait_kernel
    gait_parameters = (0.4, 1.6)
    terrain_observation_kernel = k.observations
