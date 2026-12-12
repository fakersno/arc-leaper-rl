"""One real physics world with switchable, force-limited joint targets."""

import torch
import warp as wp

from instantmimic.envs.humanoid_natural.env import NaturalHumanoidEnv


@wp.kernel(enable_backward=False)
def apply_skill_targets(
    actions: wp.array2d(dtype=float),
    reference: wp.array2d(dtype=float),
    external: wp.array2d(dtype=float),
    weight: wp.array(dtype=float),
    scale: float,
    ctrl: wp.array2d(dtype=float),
):
    e, a = wp.tid()
    walking = reference[e, a] + scale * actions[e, a]
    ctrl[e, a] = wp.lerp(walking, external[e, a], weight[e])


class SkillsHumanoidEnv(NaturalHumanoidEnv):
    """Playback only: expected inversion never triggers a hidden standing reset."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.external_ctrl = self.default_ctrl.unsqueeze(0).clone()
        self.external_weight = torch.zeros(self.num_envs, device=self.device)

    def _apply_action(self):
        wp.launch(
            apply_skill_targets,
            (self.num_envs, self.model.nu),
            inputs=[
                self._actions_wp,
                wp.from_torch(self.reference_target),
                wp.from_torch(self.external_ctrl),
                wp.from_torch(self.external_weight),
                float(self.cfg.action_scale),
                self.mjw_data.ctrl,
            ],
        )

    def _get_dones(self):
        # The controller reports failures and requires an explicit reset. A
        # backflip must not reset when the pelvis is inverted or below 0.65m.
        self.reset_terminated.zero_()
        self.reset_time_outs.zero_()
        return self.reset_terminated, self.reset_time_outs

    def _reset_idx(self, reset_mask):
        self.external_weight.masked_fill_(reset_mask, 0.0)
        super()._reset_idx(reset_mask)
