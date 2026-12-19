from pathlib import Path

import numpy as np
import pytest
import torch

from instantmimic.envs.leaper.leap_skill import AppliedForceAudit, JointOnlyLeap, LeapPhase, LeapSkill


@pytest.mark.parametrize("phase", (LeapPhase.AIRBORNE, LeapPhase.LANDING))
def test_joint_only_never_emits_a_body_wrench(phase):
    qpos = np.zeros(19, dtype=np.float32)
    qpos[2:4] = (1.0, 1.0)
    qvel = np.array((5.0, 3.0, 2.0, 0.5, -0.5, 1.0))
    assisted, joint_only = LeapSkill(), JointOnlyLeap()
    for leap in (assisted, joint_only):
        leap.phase = phase
    assert np.any(assisted.step(qpos, qvel, ground_z=0.0)[0])
    assert not np.any(joint_only.step(qpos, qvel, ground_z=0.0)[0])


def test_applied_force_audit_catches_joint_and_limb_inputs():
    audit = AppliedForceAudit.__new__(AppliedForceAudit)
    audit.generalized = torch.zeros((1, 18))
    audit.cartesian = torch.zeros((1, 14, 6))
    audit.samples = 0
    audit.check()
    for data in (audit.generalized, audit.cartesian):
        data.flatten()[-1] = 0.001
        with pytest.raises(RuntimeError, match="externally applied force"):
            audit.check()
        data.zero_()
    assert audit.samples == 1


@pytest.mark.cuda
def test_joint_only_jump_recontacts_and_stays_upright_on_flat_ground():
    from scripts import audit_joint_leap as audit

    checkpoint = Path("data/leaper/policies/arc_beast/checkpoints/agent_iter_150.pt")
    if not checkpoint.is_file():
        pytest.skip("ARC Beast checkpoint not present")
    runtime = audit.load_artifact_playback_runtime(checkpoint, num_envs=1, use_cuda_graph=True)
    cfg = runtime.execution_config.env.copy()
    with audit.open_dict(cfg):
        cfg.sim.mjcf_path = str(Path("data/leaper/terrain/live_flat.xml").resolve())
        cfg.terrain_family = 0
        cfg.episode_length_s = 60.0
        cfg.pounce_prob = 0.0
        cfg.record_leap = True
    env = audit.gym.make(runtime.semantic_config.task, cfg=cfg, render_mode=None)
    try:
        agent = audit.build_playback_agent_runtime(
            cfg=runtime.semantic_config, env=env, checkpoint_path=checkpoint, environment_cfg=cfg
        ).agent
        result = audit.evaluate(env, agent, 1.5, 10, "joint_only")
        assert result["stable_landing"], result
        assert result["force_audit_samples"] > 100
        assert result["peak_abs_root_input"] == 0.0
    finally:
        env.close()
