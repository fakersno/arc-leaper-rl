from pathlib import Path

import mujoco
import numpy as np

from instantmimic.envs.humanoid_skills.control import CanonicalFrame


def test_expert_coordinates_preserve_ground_and_mujoco_body_velocity():
    model = mujoco.MjModel.from_xml_path(
        str(Path(__file__).parents[1] / "data/humanoid/mjcf/humanoid_pd_hands.xml")
    )
    q = model.qpos0.copy()
    q[:3] = [0.2, -0.1, 1.0]
    q[3:7] = [np.cos(0.2), 0, np.sin(0.2), 0]
    v = np.linspace(-0.1, 0.2, model.nv)
    frame = CanonicalFrame(1.2, np.array([3.0, -2.0, 0.0]))
    world_q, world_v = q.copy(), v.copy()
    world_q[:3] = frame.rotation @ q[:3] + frame.translation
    mujoco.mju_mulQuat(world_q[3:7], np.array([np.cos(0.6), 0, 0, np.sin(0.6)]), q[3:7])
    world_v[:3] = frame.rotation @ v[:3]
    untouched_q, untouched_v = world_q.copy(), world_v.copy()
    recovered_q, recovered_v = frame.convert(world_q, world_v)
    np.testing.assert_allclose(recovered_q, q, atol=1e-12)
    np.testing.assert_allclose(recovered_v, v, atol=1e-12)
    np.testing.assert_array_equal(world_q, untouched_q)
    np.testing.assert_array_equal(world_v, untouched_v)
    canonical, world = mujoco.MjData(model), mujoco.MjData(model)
    canonical.qpos[:], canonical.qvel[:] = q, v
    world.qpos[:], world.qvel[:] = world_q, world_v
    mujoco.mj_forward(model, canonical)
    mujoco.mj_forward(model, world)
    np.testing.assert_allclose(
        world.xpos[1:],
        canonical.xpos[1:] @ frame.rotation.T + frame.translation,
        atol=1e-12,
    )
    for half in (slice(0, 3), slice(3, 6)):
        np.testing.assert_allclose(
            world.cvel[1:, half],
            canonical.cvel[1:, half] @ frame.rotation.T,
            atol=1e-12,
        )


def test_running_reference_can_steer_without_changing_observed_position():
    q = np.array([2.0, 3.0, 0.9, 1.0, 0.0, 0.0, 0.0])
    ref = np.array([0.0, 0.0, 0.85, 1.0, 0.0, 0.0, 0.0])
    frame = CanonicalFrame.aligned(q, ref)
    before, _ = frame.convert(q, np.zeros(6))
    frame.steer(0.05, q)
    after, _ = frame.convert(q, np.zeros(6))
    np.testing.assert_allclose(before[:3], after[:3], atol=1e-12)
    assert before[2] == after[2] == q[2]
