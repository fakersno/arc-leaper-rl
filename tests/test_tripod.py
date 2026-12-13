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
