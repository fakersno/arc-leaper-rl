"""Physical asset checks: visual detail must not alter the trained dynamics."""

from pathlib import Path

import mujoco
import numpy as np

from instantmimic.rendering.sim_assets import strip_physics_neutral_visual_assets

MODEL = Path(__file__).resolve().parents[1] / "data/leaper/leaper.xml"


def test_visual_stripping_preserves_rigid_body_dynamics():
    spec = mujoco.MjSpec.from_file(str(MODEL))
    visual = spec.compile()
    summary = strip_physics_neutral_visual_assets(spec)
    physical = spec.compile()
    assert summary.geoms == 50
    assert physical.nu == 12
    assert physical.nq == visual.nq
    np.testing.assert_allclose(physical.body_mass, visual.body_mass)
    np.testing.assert_allclose(physical.body_inertia, visual.body_inertia)
    for model in (visual, physical):
        data = mujoco.MjData(model)
        for _ in range(240):
            mujoco.mj_step(model, data)
        if model is visual:
            expected = data.qpos.copy()
        else:
            np.testing.assert_allclose(data.qpos, expected, atol=1e-10)


def test_zero_target_stance_supports_own_weight_for_ten_seconds():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    heights = []
    for _ in range(1200):
        mujoco.mj_step(model, data)
        heights.append(data.qpos[2])
    assert np.isfinite(data.qpos).all()
    assert min(heights) > 0.80
    assert np.linalg.norm(data.qpos[:2]) < 0.01
    assert abs(data.qpos[3]) > 0.999
