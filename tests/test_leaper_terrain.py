"""Terrain perception must agree with real collision geometry, including edges."""

from pathlib import Path

import mujoco
import numpy as np

from instantmimic.envs.leaper.terrain import FAMILIES, atlas, course


def test_triangle_sampler_matches_native_heightfield_rays():
    field = atlas(42)
    model = mujoco.MjModel.from_xml_path(
        str(Path("data/leaper/terrain/atlas_42.xml").resolve())
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = np.zeros(1, dtype=np.int32)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    rng = np.random.default_rng(317)
    points = []
    for x, y, _, _ in field.centers:
        points.extend(rng.uniform([x - 8, y - 8], [x + 8, y + 8], size=(12, 2)))
    for x, y in points:
        ray = mujoco.mj_ray(
            model,
            data,
            np.array([x, y, 10.0]),
            np.array([0.0, 0.0, -1.0]),
            group,
            1,
            -1,
            geom,
        )
        np.testing.assert_allclose(10 - ray, field.sample(x, y), atol=2e-6)


def test_seeded_terrain_is_reproducible_and_heldout_rubble_differs():
    a = course("rubble", 317)
    b = course("rubble", 317)
    c = course("rubble", 911)
    np.testing.assert_array_equal(a.heights, b.heights)
    assert not np.allclose(a.heights, c.heights)


def test_all_patch_borders_join_without_cliffs_and_cover_all_difficulties():
    field = atlas(42)
    assert {r["kind"] for r in field.regions} == set(FAMILIES)
    assert {r["difficulty"] for r in field.regions} == {0.35, 0.65, 1.0}
    for x in np.arange(-field.half_x + 24, field.half_x, 24):
        y = np.linspace(-field.half_y + 4, field.half_y - 4, 100)
        np.testing.assert_allclose(
            field.sample(x - 0.01, y), field.sample(x + 0.01, y), atol=1e-5
        )
    assert field.heights.min() >= 0


def test_extreme_maps_expose_the_requested_steep_geometry():
    from instantmimic.envs.leaper.extreme_terrain import make_course

    ramps = make_course("ramps", large=False)
    stairs = make_course("stairs", large=False)
    # Exclude finite-map border walls; measure the traversable interior.
    profile = ramps.heights[ramps.heights.shape[0] // 2, 8:-8]
    gradient = np.abs(np.diff(profile)) / ramps.spacing
    np.testing.assert_allclose(np.arctan(gradient.max()), np.deg2rad(30), atol=2e-6)
    profile = stairs.heights[stairs.heights.shape[0] // 2, 8:-8]
    np.testing.assert_allclose(np.abs(np.diff(profile)).max(), 0.4, atol=2e-6)
    assert profile.max() - profile.min() > 1.9


def test_extreme_collision_surface_matches_sensor(tmp_path):
    from instantmimic.envs.leaper.extreme_terrain import emit, make_course

    field = make_course("mixed", seed=911, large=False)
    path = emit(field, tmp_path / "mixed.xml")
    model = mujoco.MjModel.from_xml_path(str(path.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geom = np.zeros(1, dtype=np.int32)
    for x, y in np.random.default_rng(72).uniform([-30, -15], [30, 15], (100, 2)):
        ray = mujoco.mj_ray(
            model,
            data,
            np.array([x, y, 20.0]),
            np.array([0.0, 0.0, -1.0]),
            group,
            1,
            -1,
            geom,
        )
        np.testing.assert_allclose(20 - ray, field.sample(x, y), atol=3e-6)
