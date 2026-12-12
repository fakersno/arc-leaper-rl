"""Parametric terrain height fields for locomotion training.

A terrain is a course laid out along +x. Each feature occupies a stretch of
tiles and writes a height profile into it, carrying the running height forward
so the course stays continuous. Heights are always >= 0 because the tiles are
boxes sitting on the floor plane.

Feature kinds
    flat     constant height
    slope    linear ramp, ``grade`` metres of rise per metre
    stairs   discrete steps, ``rise`` per ``run`` metres (up or down)
    noise    multi-octave value noise mounds, ``amp`` metres peak to peak
    bumps    alternating small bumps, ``amp`` metres
    ridge    a lateral ridge across the path, ``amp`` metres high

Everything is expressed in tiles, so the emitted geometry is a grid of boxes
whose size is the tile size. Stairs use the tile size as their run, which keeps
each step a clean single-tile edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_IDS = {"flat": 0, "slope": 1, "stairs": 2, "noise": 3, "bumps": 4, "ridge": 5}


def value_noise(shape, scale, rng, octaves=3, persistence=0.5):
    """Fractal value noise in [0, 1], bilinear with smoothstep weights."""

    rows, cols = shape
    out = np.zeros((rows, cols))
    amplitude, total, frequency = 1.0, 0.0, 1.0
    for _ in range(octaves):
        cell = max(1.0, scale / frequency)
        grid_rows = int(np.ceil(rows / cell)) + 2
        grid_cols = int(np.ceil(cols / cell)) + 2
        grid = rng.random((grid_rows, grid_cols))
        ys = np.linspace(0, grid_rows - 1.001, rows)
        xs = np.linspace(0, grid_cols - 1.001, cols)
        y0 = ys.astype(int)
        x0 = xs.astype(int)
        fy = (ys - y0)[:, None]
        fx = (xs - x0)[None, :]
        fy = fy * fy * (3.0 - 2.0 * fy)
        fx = fx * fx * (3.0 - 2.0 * fx)
        g00 = grid[np.ix_(y0, x0)]
        g01 = grid[np.ix_(y0, x0 + 1)]
        g10 = grid[np.ix_(y0 + 1, x0)]
        g11 = grid[np.ix_(y0 + 1, x0 + 1)]
        out += amplitude * (
            (1 - fy) * (1 - fx) * g00
            + (1 - fy) * fx * g01
            + fy * (1 - fx) * g10
            + fy * fx * g11
        )
        total += amplitude
        amplitude *= persistence
        frequency *= 2.0
    return out / total


@dataclass
class Feature:
    kind: str
    length: float
    grade: float = 0.0
    rise: float = 0.0
    run: float = 0.0
    amp: float = 0.0
    scale: float = 2.0
    direction: int = 1
    name: str = ""

    def label(self) -> str:
        return self.name or self.kind


@dataclass
class Terrain:
    tile: float
    nx: int
    ny: int
    heights: np.ndarray
    labels: np.ndarray
    features: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    origin_x: float = 0.0
    origin_y: float = 0.0

    def tile_centre(self, i, j):
        return (
            self.origin_x + (i - self.nx // 2) * self.tile,
            self.origin_y + (j - self.ny // 2) * self.tile,
        )

    def region_rows(self):
        """(name, kind, x_start, x_end, height_min, height_max) per feature."""

        rows = []
        for feature, start, stop in self.spans:
            block = self.heights[start:stop]
            x0 = self.origin_x + (start - self.nx // 2) * self.tile
            x1 = self.origin_x + (stop - self.nx // 2) * self.tile
            rows.append(
                (
                    feature.label(),
                    feature.kind,
                    float(x0),
                    float(x1),
                    float(block.min()),
                    float(block.max()),
                )
            )
        return rows

    def summary(self):
        return [
            "%-11s %-6s x %6.1f -> %6.1f m | height %.3f .. %.3f m"
            % (name, kind, x0, x1, low, high)
            for name, kind, x0, x1, low, high in self.region_rows()
        ]


def build_terrain(features, tile=0.4, width=6.0, seed=7, origin_x=0.0, origin_y=0.0):
    """Lay the features out along +x and return the height and label grids."""

    rng = np.random.default_rng(seed)
    total_length = sum(f.length for f in features)
    nx = max(1, int(round(total_length / tile)))
    ny = max(1, int(round(width / tile)))
    heights = np.zeros((nx, ny))
    labels = np.zeros((nx, ny), dtype=int)

    cursor = 0
    base = 0.0
    spans = []
    for feature in features:
        count = max(1, int(round(feature.length / tile)))
        stop = min(nx, cursor + count)
        span = stop - cursor
        if span <= 0:
            continue
        index = np.arange(span)
        profile = np.full(span, base)

        if feature.kind == "slope":
            profile = base + feature.direction * feature.grade * index * tile
        elif feature.kind == "stairs":
            run_tiles = max(1, int(round(feature.run / tile))) if feature.run else 1
            steps = (index // run_tiles) + 1
            profile = base + feature.direction * feature.rise * steps
        elif feature.kind == "noise":
            block = value_noise((span, ny), max(feature.scale / tile, 1.0), rng)
            window = np.minimum(1.0, np.minimum(index + 1, span - index) / 3.0)
            profile = base + feature.amp * (block - block.min()) / max(
                float(block.max() - block.min()), 1e-6
            ) * window[:, None]
        elif feature.kind == "bumps":
            checker = ((index[:, None] + np.arange(ny)[None, :]) % 2).astype(float)
            window = np.minimum(1.0, np.minimum(index + 1, span - index) / 3.0)
            profile = base + feature.amp * checker * window[:, None]
        elif feature.kind == "ridge":
            centre = span // 2
            shape = np.clip(1.0 - np.abs(index - centre) / max(1.0, span / 4.0), 0.0, 1.0)
            profile = base + feature.amp * shape

        block = np.asarray(profile)
        if block.ndim == 1:
            block = block[:, None]
        heights[cursor:stop] = block
        labels[cursor:stop] = FEATURE_IDS[feature.kind]
        # The next feature continues from where this one ends, so the course
        # stays continuous instead of jumping at every boundary.
        base = float(block[-1].mean())
        spans.append((feature, cursor, stop))
        cursor = stop

    heights = np.maximum(heights, 0.0)
    return Terrain(
        tile=tile,
        nx=nx,
        ny=ny,
        heights=heights,
        labels=labels,
        features=list(features),
        spans=spans,
        origin_x=origin_x,
        origin_y=origin_y,
    )


def preset(name, tile=0.4, width=6.0, seed=7, scale=1.0):
    """Ready-made courses. ``scale`` stretches heights for a harder setting."""

    s = scale
    if name == "mixed":
        # The climbs have to fund the descents: every height stays >= 0 because
        # the tiles sit on the floor plane.
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("slope", 5.0, grade=0.12 * s, name="ramp_up"),
            Feature("flat", 2.0, name="plateau"),
            Feature("stairs", 3.0, rise=0.06 * s, run=tile, name="stairs_down", direction=-1),
            Feature("noise", 6.0, amp=0.08 * s, scale=2.0, name="mounds"),
            Feature("bumps", 4.0, amp=0.03 * s, name="bumps"),
            Feature("ridge", 3.0, amp=0.06 * s, name="ridge"),
            Feature("slope", 4.0, grade=0.04 * s, name="ramp_down", direction=-1),
            Feature("flat", 2.0, name="runout"),
        ]
    elif name == "slope_up":
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("slope", 8.0, grade=0.12 * s, name="ramp_up"),
            Feature("flat", 3.0, name="top"),
        ]
    elif name == "slope_down":
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("slope", 6.0, grade=0.12 * s, name="ramp_up"),
            Feature("flat", 2.0, name="plateau"),
            Feature("slope", 6.0, grade=0.12 * s, name="ramp_down", direction=-1),
            Feature("flat", 3.0, name="runout"),
        ]
    elif name == "stairs_up":
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("stairs", 6.0, rise=0.08 * s, run=tile, name="stairs_up"),
            Feature("flat", 3.0, name="top"),
        ]
    elif name == "stairs_down":
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("stairs", 5.0, rise=0.08 * s, run=tile, name="stairs_up"),
            Feature("flat", 2.0, name="plateau"),
            Feature("stairs", 5.0, rise=0.08 * s, run=tile, name="stairs_down", direction=-1),
            Feature("flat", 3.0, name="runout"),
        ]
    elif name == "noise":
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("noise", 12.0, amp=0.10 * s, scale=2.5, name="mounds"),
            Feature("flat", 3.0, name="runout"),
        ]
    elif name == "bumps":
        features = [
            Feature("flat", 3.0, name="apron"),
            Feature("bumps", 10.0, amp=0.03 * s, name="bumps"),
            Feature("flat", 3.0, name="runout"),
        ]
    else:
        raise SystemExit(f"unknown preset {name!r}")
    return build_terrain(features, tile=tile, width=width, seed=seed)
