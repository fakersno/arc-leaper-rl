"""Seeded heightfield atlas and standalone courses, in physical metres.

The CPU sampler uses the same triangle split as MuJoCo's collision surface.
Families share smooth borders, so traversing from one patch to another is safe.
"""

import json
import os
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

FAMILIES = (
    "flat",
    "ramps",
    "stairs",
    "cross_slope",
    "rubble",
    "blocks",
    "ridges",
    "pits",
)
PATCH = 24.0
SPACING = 0.25


def feature(kind, x, y, difficulty, rng):
    window = np.clip((11.5 - np.maximum(abs(x), abs(y))) / 2, 0, 1)
    window = window * window * (3 - 2 * window)
    d = difficulty
    hump = np.clip(7 - np.abs(x), 0, 6)
    if kind == "flat":
        z = np.zeros_like(x)
    elif kind == "ramps":
        z = hump * np.tan(np.deg2rad(15 * d))
    elif kind == "stairs":
        z = np.floor(hump / 0.75) * (0.18 * d)
    elif kind == "cross_slope":
        z = np.clip(y, -6, 6) * np.tan(np.deg2rad(12 * d))
    elif kind == "rubble":
        noise = gaussian_filter(rng.normal(size=x.shape), 1.4)
        noise /= max(float(np.max(np.abs(noise))), 1e-6)
        z = noise * 0.25 * d
    elif kind == "blocks":
        gx = np.floor((x + 12) / 1.25).astype(int)
        gy = np.floor((y + 12) / 1.25).astype(int)
        levels = rng.uniform(0, 0.30 * d, size=(22, 22))
        z = levels[gy, gx]
        # Separated square rubble blocks, not one universal checker pattern.
        z *= (np.mod(x + 12, 1.25) < 0.80) & (np.mod(y + 12, 1.25) < 0.80)
    elif kind == "ridges":
        z = 0.30 * d * np.maximum(0, np.cos(x * 2 * np.pi / 2.5)) ** 4
        z += 0.08 * d * np.sin(y * 2 * np.pi / 4)
    elif kind == "pits":
        z = (
            -0.30
            * d
            * np.maximum(0, np.cos(x * 2 * np.pi / 3.5) * np.cos(y * 2 * np.pi / 4))
            ** 3
        )
    else:
        raise ValueError(f"Unknown terrain: {kind}")
    return z * window


@dataclass
class Heightfield:
    heights: np.ndarray
    spacing: float
    centers: np.ndarray
    regions: list
    seed: int

    @property
    def half_x(self):
        return (self.heights.shape[1] - 1) * self.spacing / 2

    @property
    def half_y(self):
        return (self.heights.shape[0] - 1) * self.spacing / 2

    def sample(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        gx = np.clip(
            (x + self.half_x) / self.spacing, 0, self.heights.shape[1] - 1.00001
        )
        gy = np.clip(
            (y + self.half_y) / self.spacing, 0, self.heights.shape[0] - 1.00001
        )
        ix = gx.astype(int)
        iy = gy.astype(int)
        fx = gx - ix
        fy = gy - iy
        a = self.heights[iy, ix]
        b = self.heights[iy, ix + 1]
        c = self.heights[iy + 1, ix]
        d = self.heights[iy + 1, ix + 1]
        return np.where(
            fx >= fy,
            a * (1 - fx) + b * (fx - fy) + d * fy,
            a * (1 - fy) + c * (fy - fx) + d * fx,
        )


def atlas(seed=42, levels=(0.35, 0.65, 1.0)):
    width = PATCH * len(FAMILIES)
    height = PATCH * len(levels)
    xs = np.arange(round(width / SPACING) + 1) * SPACING - width / 2
    ys = np.arange(round(height / SPACING) + 1) * SPACING - height / 2
    out = np.full((len(ys), len(xs)), 1.6)
    centers = []
    regions = []
    for level, difficulty in enumerate(levels):
        for family, kind in enumerate(FAMILIES):
            cx = -width / 2 + PATCH * (family + 0.5)
            cy = -height / 2 + PATCH * (level + 0.5)
            ix = np.where(abs(xs - cx) <= PATCH / 2)[0]
            iy = np.where(abs(ys - cy) <= PATCH / 2)[0]
            x, y = np.meshgrid(xs[ix] - cx, ys[iy] - cy)
            rng = np.random.default_rng(seed + family * 101 + level * 1009)
            out[np.ix_(iy, ix)] = 1.6 + feature(kind, x, y, difficulty, rng)
            centers.append([cx, cy, float(family), float(level)])
            regions.append(
                dict(
                    kind=kind,
                    level=level,
                    difficulty=difficulty,
                    center=[cx, cy],
                    maximum_slope_degrees=15 * difficulty
                    if kind == "ramps"
                    else 12 * difficulty
                    if kind == "cross_slope"
                    else None,
                    stair_rise=0.18 * difficulty if kind == "stairs" else None,
                )
            )
    # Ensure native binary loader normalization is exactly identity (min=0,max=1).
    out[[0, -1], :] = 0
    out[:, [0, -1]] = 0
    return Heightfield(
        out.astype(np.float32),
        SPACING,
        np.array(centers, dtype=np.float32),
        regions,
        seed,
    )


def course(kind, seed=317, difficulty=1.0, variation=True):
    if not 0 < difficulty <= 1.0:
        raise ValueError(
            "Difficulty must be in (0, 1]; the authored physical range is validated there"
        )
    coords = np.arange(193) * SPACING - 24
    x, y = np.meshgrid(coords, coords)
    rng = np.random.default_rng(seed)
    sx, sy = rng.uniform(1.0, 1.12, size=2)
    if not variation:
        sx, sy = 1.0, 1.0
    # Repeat a full patch twice in X while keeping a wide safety margin in Y.
    local_x = (np.mod(x + 12, PATCH) - 12) / sx
    local_y = np.clip(y / sy, -12, 12)
    z = 1.6 + feature(kind, local_x, local_y, difficulty, rng)
    z[[0, -1], :] = 0
    z[:, [0, -1]] = 0
    regions = [
        dict(
            kind=kind,
            difficulty=difficulty,
            center=[0, 0],
            level=0,
            longitudinal_scale=float(sx),
            lateral_scale=float(sy),
            slope_degrees=float(
                np.rad2deg(np.arctan(np.tan(np.deg2rad(15 * difficulty)) / sx))
            )
            if kind == "ramps"
            else None,
            side_slope_degrees=float(
                np.rad2deg(np.arctan(np.tan(np.deg2rad(12 * difficulty)) / sy))
            )
            if kind == "cross_slope"
            else None,
            stair_rise=0.18 * difficulty if kind == "stairs" else None,
        )
    ]
    return Heightfield(
        z.astype(np.float32),
        SPACING,
        np.array([[0, 0, FAMILIES.index(kind), 0]], dtype=np.float32),
        regions,
        seed,
    )


def write_model(field, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    height = float(field.heights.max())
    data = (field.heights / height).astype("<f4")
    binary = target.with_suffix(".bin")
    binary.write_bytes(struct.pack("<ii", *data.shape) + data.tobytes())
    tree = ET.parse("data/leaper/leaper.xml")
    root = tree.getroot()
    # The generated XML and its collision data stay together; meshes remain shared.
    mesh_dir = Path("data/leaper/meshes").resolve()

    def relative_or_absolute(path, start):
        try:
            return os.path.relpath(path, start).replace("\\", "/")
        except ValueError:  # Windows cannot form relative paths across drives.
            return Path(path).as_posix()

    root.find("compiler").set(
        "meshdir", relative_or_absolute(mesh_dir, target.parent.resolve())
    )
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "hfield",
        name="terrain",
        file=relative_or_absolute(binary.resolve(), mesh_dir),
        size=f"{field.half_x} {field.half_y} {height} .2",
    )
    ET.SubElement(
        asset,
        "material",
        name="terrain_mat",
        rgba=".32 .34 .30 1",
        specular=".05",
        shininess=".1",
    )
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="terrain_surface",
        type="hfield",
        hfield="terrain",
        material="terrain_mat",
        contype="1",
        conaffinity="2",
        friction="1 .02 .002",
        group="0",
    )
    ET.indent(root)
    tree.write(target, encoding="unicode")
    np.savez_compressed(
        target.with_suffix(".npz"),
        heights=field.heights,
        spacing=field.spacing,
        centers=field.centers,
    )
    target.with_suffix(".json").write_text(
        json.dumps(
            dict(
                seed=field.seed,
                spacing=field.spacing,
                shape=list(field.heights.shape),
                half_size=[field.half_x, field.half_y],
                regions=field.regions,
                height_min=float(field.heights.min()),
                height_max=height,
            ),
            indent=2,
        )
    )
    return target
