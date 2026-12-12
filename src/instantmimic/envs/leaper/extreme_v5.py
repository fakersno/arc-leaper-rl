"""A three-support walking reference at 3m/s, transitioning to sprint trot."""

from .extreme_v3 import ExtremeSlopeFeedbackLeaperEnv


class ExtremeWalkRunLeaperEnv(ExtremeSlopeFeedbackLeaperEnv):
    gait_parameters = (4.0, 5.0)
