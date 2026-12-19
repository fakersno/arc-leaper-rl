from types import SimpleNamespace

import numpy as np
import torch

from instantmimic.envs.leaper.navigation import Navigator, route


def test_route_detour_and_blocked_goal():
    boxes = np.array([[22.9, -2.6, 4, 25.1, 0.4, 6.4]])
    path = route((15, 0), (33, 0), boxes, (128, 64))
    assert len(path) and path[:, 1].max() >= 2
    assert not len(route((15, 0), (24, 0), boxes, (128, 64)))


def test_jump_checks_roof_direction_cloud_and_map_edge():
    raw = SimpleNamespace(
        half_x=128, half_y=64, cloud_boxes=torch.tensor([[-4, -3, 8, 10, 3, 8.3]])
    )
    nav = Navigator(raw)
    hits = np.tile([0.0, 0.0, 4.0, 1.0], (32, 1))
    q = np.array([3.0, 0.0, 5.2])
    assert not nav.clear(q, 0, hits)
    q[0] = 20
    assert nav.clear(q, 0, hits)
    assert not nav.clear(q, np.pi, hits)
    hits[0, :3] = [21, 0, 8]
    assert not nav.clear(q, 0, hits)
    q[0] = 100
    assert not nav.clear(q, 0, hits)
