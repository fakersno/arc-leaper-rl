"""Display changes preserve near-field surface and simulator snapshots."""

from pathlib import Path

import mujoco
import numpy as np

from instantmimic.rendering.leaper_lod import REGISTRY, build, release, update
from play_leaper_live import flat_clearance, follow_height, interpolate


def test_near_terrain_lod_matches_collision_field():
    path = Path("data/leaper/terrain/live_blocks.xml")
    original = mujoco.MjModel.from_xml_path(str(path.resolve()))
    before = len(REGISTRY)
    visual = build(path)
    q = original.qpos0.copy()
    q[:3] = [-9, 0, 5.5]
    update(visual, q)
    a = mujoco.MjData(original)
    b = mujoco.MjData(visual)
    mujoco.mj_forward(original, a)
    mujoco.mj_kinematics(visual, b)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    for x, y in np.random.default_rng(41).uniform([-17, -8], [-1, 8], size=(70, 2)):
        origin = np.array([x, y, 20.0])
        down = np.array([0.0, 0.0, -1.0])
        d0 = mujoco.mj_ray(original, a, origin, down, group, 1, -1, gid)
        d1 = mujoco.mj_ray(visual, b, origin, down, group, 1, -1, gid)
        np.testing.assert_allclose(d0, d1, atol=2e-6)
    release(visual)
    assert len(REGISTRY) == before


def test_interpolation_preserves_simulator_snapshots_and_quaternion():
    a = np.zeros(19)
    b = np.zeros(19)
    a[3] = 1
    b[3] = -1
    b[0] = 3
    olda = a.copy()
    oldb = b.copy()
    out = interpolate(a, b, 0.5)
    np.testing.assert_array_equal(a, olda)
    np.testing.assert_array_equal(b, oldb)
    assert not np.shares_memory(a, out)
    np.testing.assert_allclose(np.linalg.norm(out[3:7]), 1)
    np.testing.assert_allclose(out[0], 1.5)


def test_camera_damping_is_frame_rate_independent():
    assert follow_height(None, 5.0, 0.01) == 5.0
    assert follow_height(1.0, 5.0, 0.01) == 5.0
    halfway = follow_height(5.0, 5.1, 1 / 60)
    assert 5.0 < halfway < 5.1
    np.testing.assert_allclose(
        follow_height(halfway, 5.1, 1 / 60), follow_height(5.0, 5.1, 1 / 30)
    )


def test_clearance_presets():
    assert flat_clearance(3) == 0.8
    assert flat_clearance(-3) == flat_clearance(9) == flat_clearance(0) == 1.0


def test_contact_policy_tuning_is_scoped_to_the_trained_model():
    from play_leaper_live import run_speed

    assert run_speed("mixed", 3.5, True) == 3.0
    assert run_speed("flat", 3.5, True) == 3.5
    assert run_speed("mixed", 9.0, False) == 9.0
    assert flat_clearance(3.5, True) == 0.65
    assert flat_clearance(-1.5, True) == 0.8
    assert flat_clearance(-1.5, False) == flat_clearance(3.5, False) == 1.0
