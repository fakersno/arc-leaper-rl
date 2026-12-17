import math

import cv2
import mujoco
import numpy as np

from instantmimic.rendering.leaper_camera import OrbitCamera


def test_orbit_pan_and_reattach():
    orbit = OrbitCamera()
    cam = mujoco.MjvCamera()
    orbit.apply(cam, 0)
    orbit.mouse(cv2.EVENT_LBUTTONDOWN, 10, 10, 0)
    orbit.mouse(cv2.EVENT_MOUSEMOVE, 110, 1000, cv2.EVENT_FLAG_LBUTTON)
    cam.lookat[:] = [1, 2, 3]
    orbit.apply(cam, math.pi)
    assert cam.azimuth == 120 and cam.elevation == -89
    np.testing.assert_equal(cam.lookat, [1, 2, 3])
    orbit.mouse(cv2.EVENT_RBUTTONDOWN, 0, 0, 0)
    orbit.mouse(cv2.EVENT_MOUSEMOVE, 100, 50, cv2.EVENT_FLAG_RBUTTON)
    fixed = orbit.center.copy()
    assert not np.allclose(fixed, cam.lookat)
    cam.lookat[:] = 10
    orbit.apply(cam, 0)
    np.testing.assert_equal(cam.lookat, fixed)
    orbit.key(ord("f"))
    cam.lookat[:] = 10
    orbit.apply(cam, 0)
    np.testing.assert_equal(cam.lookat, [10, 10, 10])
    assert cam.azimuth == 155


def test_zoom_and_presets():
    orbit = OrbitCamera()
    cam = mujoco.MjvCamera()
    for _ in range(50):
        orbit.mouse(cv2.EVENT_MOUSEWHEEL, 0, 0, 120 << 16)
    assert orbit.distance == 1.5
    for _ in range(50):
        orbit.mouse(cv2.EVENT_MOUSEWHEEL, 0, 0, (-120 & 65535) << 16)
    assert orbit.distance == 40
    for angle in (0, 90, 180, 0, 155):
        orbit.key(9)
        orbit.apply(cam, math.pi / 2)
        assert cam.azimuth == angle + 90 and cam.distance == 40
    orbit.key(ord("H"))
    assert orbit.distance == 6.6 and orbit.index == 0
