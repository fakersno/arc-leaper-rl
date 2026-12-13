import numpy as np
import pytest

from instantmimic.envs.leaper.tripod import LEGS, Tripod


@pytest.mark.parametrize("leg", LEGS)
def test_tripod(leg):
    q = np.r_[-9, 0, 5.17, 1, np.zeros(15)]
    v = np.r_[3.0, np.zeros(17)]
    robot = Tripod("data/leaper/terrain/live_flat.xml", leg, q, v)
    assert robot.model.nu == 9
    assert robot.model.body_mass.sum() == 140
    assert robot.data.qvel[0] == 3
    for _ in range(90):
        pose = robot.step(1.2, 0.0)
        assert pose[2] > 4.6
        assert robot.data.xmat[1, 8] > 0.8
    assert pose[0] > -7
    assert not robot.data.xfrc_applied[:, :3].any()
    for _ in range(60):
        pose = robot.step(0, 0)
    stopped = pose[0]
    for _ in range(90):
        pose = robot.step(-1, 0)
    assert pose[0] < stopped - 1


@pytest.mark.parametrize("leg", LEGS)
def test_turn_and_recover_on_three_legs(leg):
    import math

    import mujoco

    path = "data/leaper/terrain/live_flat.xml"
    intact = mujoco.MjModel.from_xml_path(path)
    robot = Tripod(path, leg, np.r_[-9, 0, 5.17, 1, np.zeros(15)], np.zeros(18))
    groups = intact.geom_group.copy()
    robot.show_leg(intact, False)
    assert np.any(intact.geom_group != groups)
    robot.show_leg(intact, True)
    np.testing.assert_array_equal(intact.geom_group, groups)
    assert mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, leg + "_foot") == -1
    for speed, turn in [(0.85, 0), (0, 0.45), (0, -0.45), (0, 0)]:

        def yaw():
            return math.atan2(robot.data.xmat[1, 3], robot.data.xmat[1, 0])

        before = yaw()
        for _ in range(60):
            robot.step(speed, turn)
            assert robot.data.xmat[1, 8] > 0.90
            assert not robot.data.xfrc_applied[:, :3].any()
            assert abs(robot.data.xfrc_applied[1, 3:]).max() <= 3800
        if turn:
            assert math.remainder(yaw() - before, math.tau) * np.sign(turn) > 0.3
    robot.step(0, 0, assist=False)
    assert not robot.data.xfrc_applied.any()
