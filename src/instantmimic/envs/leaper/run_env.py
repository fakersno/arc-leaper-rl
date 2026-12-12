"""Fast run/turn task; the original walk task keeps its authored behaviour."""

from . import run_kernels as k
from .env import LeaperEnv


class RunningLeaperEnv(LeaperEnv):
    command_kernel = k.command_kernel
    gait_kernel = k.gait_kernel
    reward_kernel = k.reward_kernel
