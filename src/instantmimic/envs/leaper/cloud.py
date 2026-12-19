"""GPU terrain lidar. World hits are retained for 16 control ticks."""

import numpy as np
import warp as wp

from .terrain_kernels import heading, sample


def extract_scene_obbs(model):
    """Extract 15-float OBB rows (center, axes x/y/z, half-extents) for static box geoms."""
    import mujoco

    rows = []
    rot = np.zeros(9, dtype=np.float64)
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.bodyid[0] or geom.type[0] != mujoco.mjtGeom.mjGEOM_BOX or not geom.contype[0]:
            continue
        mujoco.mju_quat2Mat(rot, np.asarray(geom.quat, dtype=np.float64))
        mat = rot.reshape(3, 3)
        # Columns of mat are local x, y, z axes in world frame.
        rows.append([
            *geom.pos.tolist(),
            *mat[:, 0].tolist(),
            *mat[:, 1].tolist(),
            *mat[:, 2].tolist(),
            *geom.size.tolist(),
        ])
    if not rows:
        return np.zeros((0, 15), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


@wp.func
def nearest_box(origin: wp.vec3, direction: wp.vec3, boxes: wp.array2d(dtype=float)):
    limit = float(8.001)
    for i in range(boxes.shape[0]):
        near = float(0.0)
        far = limit
        for axis in range(3):
            d = direction[axis]
            lo = boxes[i, axis] - origin[axis]
            hi = boxes[i, axis + 3] - origin[axis]
            if wp.abs(d) < 1.0e-7:
                if lo > 0.0 or hi < 0.0:
                    far = -1.0
            else:
                near = wp.max(near, wp.min(lo / d, hi / d))
                far = wp.min(far, wp.max(lo / d, hi / d))
        if near <= far:
            limit = near
    return limit


@wp.kernel(enable_backward=False)
def scan(
    q: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    boxes: wp.array2d(dtype=float),
    cache: wp.array3d(dtype=float),
):
    e, j = wp.tid()
    t = int(steps[e] % wp.int64(16))
    f = heading(q, e)
    # Eight directions per elevation, interleaved between sweeps.
    a = 6.2831853 * (float(j % 8) + float((t * 7 + j // 8 * 3) % 16) / 16.0) / 8.0
    c = wp.cos(a)
    s = wp.sin(a)
    slope = -0.2 - 0.16 * float((j // 8) * (j // 8))
    if boxes.shape[0] > 0 and j < 16:
        slope = wp.where(j < 8, 0.0, 0.95)
    direction = wp.normalize(
        wp.vec3(
            c * f[0] - s * f[1],
            c * f[1] + s * f[0],
            slope,
        )
    )
    origin = wp.vec3(q[e, 0], q[e, 1], q[e, 2])
    ix = t * 32 + j
    cache[e, ix, 3] = 0.0
    limit = nearest_box(origin, direction, boxes)
    if limit <= 8.0:
        wall = origin + direction * limit
        for axis in range(3):
            cache[e, ix, axis] = wall[axis]
        cache[e, ix, 3] = 1.0
    for k in range(1, 65):
        if float(k - 1) * 0.125 >= limit:
            break
        p = origin + direction * (float(k) * 0.125)
        if wp.abs(p[0]) >= hx or wp.abs(p[1]) >= hy:
            break
        if p[2] <= sample(h, p[0], p[1], hx, hy, spacing):
            lo = float(k - 1) * 0.125
            for b in range(4):
                mid = lo + 0.0625 / wp.pow(2.0, float(b))
                hit = origin + direction * mid
                if hit[2] > sample(h, hit[0], hit[1], hx, hy, spacing):
                    lo = mid
            hit = origin + direction * wp.min(lo, limit)
            for d in range(3):
                cache[e, ix, d] = hit[d]
            cache[e, ix, 3] = 1.0
            break


@wp.func
def nearest_obb(
    origin: wp.vec3,
    direction: wp.vec3,
    obbs: wp.array2d(dtype=float),
):
    """Ray-OBB intersection for rotated boxes, ramps, and overhangs.

    Each row of ``obbs`` packs 15 floats:
    center(3), local-x axis(3), local-y axis(3), local-z axis(3), half-extents(3).
    """
    limit = float(8.001)
    for i in range(obbs.shape[0]):
        rel = wp.vec3(
            origin[0] - obbs[i, 0],
            origin[1] - obbs[i, 1],
            origin[2] - obbs[i, 2],
        )
        near = float(0.0)
        far = limit
        for axis in range(3):
            base = 3 + axis * 3
            ax = wp.vec3(obbs[i, base], obbs[i, base + 1], obbs[i, base + 2])
            o_loc = wp.dot(rel, ax)
            d_loc = wp.dot(direction, ax)
            half = obbs[i, 12 + axis]
            if wp.abs(d_loc) < 1.0e-7:
                if o_loc < -half or o_loc > half:
                    far = -1.0
            else:
                t1 = (-half - o_loc) / d_loc
                t2 = (half - o_loc) / d_loc
                near = wp.max(near, wp.min(t1, t2))
                far = wp.min(far, wp.max(t1, t2))
        if near <= far:
            limit = near
    return limit


@wp.func
def nearest_sphere(
    origin: wp.vec3,
    direction: wp.vec3,
    spheres: wp.array2d(dtype=float),
):
    """Ray-sphere intersection for dynamic obstacles / actors (cx, cy, cz, r)."""
    limit = float(8.001)
    for i in range(spheres.shape[0]):
        oc = wp.vec3(
            origin[0] - spheres[i, 0],
            origin[1] - spheres[i, 1],
            origin[2] - spheres[i, 2],
        )
        r = spheres[i, 3]
        if r > 0.0:
            b = wp.dot(oc, direction)
            c = wp.dot(oc, oc) - r * r
            disc = b * b - c
            if disc >= 0.0:
                t = -b - wp.sqrt(disc)
                if t >= 0.0 and t < limit:
                    limit = t
    return limit


@wp.kernel(enable_backward=False)
def scan_3d(
    q: wp.array2d(dtype=float),
    steps: wp.array(dtype=wp.int64),
    h: wp.array2d(dtype=float),
    hx: float,
    hy: float,
    spacing: float,
    obbs: wp.array2d(dtype=float),
    spheres: wp.array2d(dtype=float),
    cache: wp.array3d(dtype=float),
):
    """3D terrain + OBB (rotated/overhang) + dynamic sphere raycast."""
    e, j = wp.tid()
    t = int(steps[e] % wp.int64(16))
    f = heading(q, e)
    a = 6.2831853 * (float(j % 8) + float((t * 7 + j // 8 * 3) % 16) / 16.0) / 8.0
    c = wp.cos(a)
    s = wp.sin(a)
    slope = -0.2 - 0.16 * float((j // 8) * (j // 8))
    if (obbs.shape[0] > 0 or spheres.shape[0] > 0) and j < 16:
        slope = wp.where(j < 8, 0.0, 0.95)
    direction = wp.normalize(
        wp.vec3(
            c * f[0] - s * f[1],
            c * f[1] + s * f[0],
            slope,
        )
    )
    origin = wp.vec3(q[e, 0], q[e, 1], q[e, 2])
    ix = t * 32 + j
    cache[e, ix, 3] = 0.0
    limit = wp.min(
        nearest_obb(origin, direction, obbs),
        nearest_sphere(origin, direction, spheres),
    )
    if limit <= 8.0:
        wall = origin + direction * limit
        for axis in range(3):
            cache[e, ix, axis] = wall[axis]
        cache[e, ix, 3] = 1.0
    for k in range(1, 65):
        if float(k - 1) * 0.125 >= limit:
            break
        p = origin + direction * (float(k) * 0.125)
        if wp.abs(p[0]) >= hx or wp.abs(p[1]) >= hy:
            break
        if p[2] <= sample(h, p[0], p[1], hx, hy, spacing):
            lo = float(k - 1) * 0.125
            for b in range(4):
                mid = lo + 0.0625 / wp.pow(2.0, float(b))
                hit = origin + direction * mid
                if hit[2] > sample(h, hit[0], hit[1], hx, hy, spacing):
                    lo = mid
            hit = origin + direction * wp.min(lo, limit)
            for d in range(3):
                cache[e, ix, d] = hit[d]
            cache[e, ix, 3] = 1.0
            break


@wp.kernel(enable_backward=False)
def project(
    q: wp.array2d(dtype=float),
    cache: wp.array3d(dtype=float),
    obs: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    # One sample per elevation per sweep. Rotate the selection across the ring.
    ix = (j // 4) * 32 + (j % 4) * 8 + ((j // 4) * 3 + j % 4) % 8
    f = heading(q, e)
    x = cache[e, ix, 0] - q[e, 0]
    y = cache[e, ix, 1] - q[e, 1]
    z = cache[e, ix, 2] - q[e, 2]
    v = cache[e, ix, 3]
    if x * x + y * y + z * z > 64.0:
        v = 0.0
    i = 144 + j * 4
    obs[e, i] = v * (x * f[0] + y * f[1])
    obs[e, i + 1] = v * (y * f[0] - x * f[1])
    obs[e, i + 2] = v * z
    obs[e, i + 3] = v
