"""Goal tracking on the indoor flat floor. Map geometry and hits are in metres."""

import heapq
import math

import numpy as np


def route(start, goal, boxes, extent):
    """A* on a half-metre grid inflated by the walking footprint."""
    size = np.asarray(extent, dtype=int) * 2
    grid = np.zeros(tuple(2 * size + 1), bool)
    for b in boxes:
        if b[2] >= 7:
            continue
        lo = np.maximum(0, np.ceil((b[:2] - 1.65) * 2).astype(int) + size)
        hi = np.floor((b[3:5] + 1.65) * 2).astype(int) + size
        grid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1] = True
    grid[:4] = grid[-4:] = True
    grid[:, :4] = grid[:, -4:] = True
    a, b = [tuple(np.rint(np.asarray(x) * 2).astype(int) + size) for x in (start, goal)]
    if any(min(n) < 0 or np.any(n >= np.array(grid.shape)) or grid[n] for n in (a, b)):
        return np.empty((0, 2))
    queue = [(0, 0, a)]
    parent = {a: None}
    costs = {a: 0}
    while queue:
        _, cost, n = heapq.heappop(queue)
        if cost > costs[n]:
            continue
        if n == b:
            path = []
            while n is not None:
                path.append(n)
                n = parent[n]
            return (np.array(path[::-1]) - size) * 0.5
        x, y = n
        for dx, dy in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ):
            m = (x + dx, y + dy)
            if grid[m] or grid[x + dx, y] or grid[x, y + dy]:
                continue
            g = cost + math.hypot(dx, dy)
            if g < costs.get(m, math.inf):
                costs[m] = g
                parent[m] = n
                heapq.heappush(queue, (g + math.dist(m, b), g, m))
    return np.empty((0, 2))


class Navigator:
    def __init__(self, raw, goal=(84.0, 0.0)):
        self.boxes = raw.cloud_boxes.cpu().numpy()
        self.extent = np.array([raw.half_x, raw.half_y])
        self.goal = np.asarray(goal)
        self.path = None
        self.jumped = False
        self.status = "AUTO"

    def clear(self, q, yaw, hits):
        # Conservative swept envelope including launch, flight and landing.
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        end = q[:2] + 40 * direction
        if np.any(np.maximum(abs(q[:2]), abs(end)) + 2.5 >= self.extent):
            return False
        samples = q[:2] + np.arange(-1.0, 40.1, 0.5)[:, None] * direction
        for b in self.boxes:
            if b[2] > q[2] + 13 or b[5] < q[2] - 1.4:
                continue
            if np.any(
                np.all((samples >= b[:2] - 2.4) & (samples <= b[3:5] + 2.4), axis=1)
            ):
                return False
        valid = hits[hits[:, 3] > 0, :3] - q[:3]
        if len(valid) < 16:
            return False
        ahead = valid[:, :2] @ direction
        side = valid[:, :2] @ np.array([-direction[1], direction[0]])
        return not np.any((valid[:, 2] > -0.65) & (ahead > -1.8) & (abs(side) < 2.2))

    def step(self, q, yaw, hits, skill):
        if skill.active:
            return 4.0, 0.0
        if self.path is None:
            self.path = route(q[:2], self.goal, self.boxes, self.extent)
        if not len(self.path):
            self.status = "NO ROUTE"
            return 0.0, 0.0
        distance = np.linalg.norm(self.goal - q[:2])
        if distance < 1.6 or self.status == "ARRIVED":
            self.status = "ARRIVED"
            return 0.0, 0.0
        offset = self.path - q[:2]
        nearest = np.argmin((offset**2).sum(1))
        delta = offset[min(nearest + 7, len(offset) - 1)]
        error = math.remainder(math.atan2(delta[1], delta[0]) - yaw, math.tau)
        forward = (
            0.0
            if abs(error) > 0.85
            else 2.2
            if abs(error) > 0.22 or distance < 6
            else 4.2
        )
        # Steer away from near side returns; ignore floor and ceiling.
        points = hits[hits[:, 3] > 0, :3] - q[:3]
        c, s = math.cos(yaw), math.sin(yaw)
        ahead = points[:, 0] * c + points[:, 1] * s
        lateral = points[:, 1] * c - points[:, 0] * s
        side = lateral[(ahead > 0) & (ahead < 4) & (abs(points[:, 2]) < 0.65)]
        left = side[side > 0.25].min(initial=2.5)
        right = (-side[side < -0.25]).min(initial=2.5)
        turn = np.clip(2.4 * error + 0.35 * (left - right), -0.95, 0.95)
        if min(left, right) < 2.35:
            forward = min(forward, 2.2)
        if (
            not self.jumped
            and distance > 40
            and abs(error) < 0.12
            and self.clear(q, yaw, hits)
        ):
            self.jumped = skill.trigger()
        return float(forward), float(turn)
