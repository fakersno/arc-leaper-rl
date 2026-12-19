"""Stronger, long-play terrain maps. Existing terrain releases remain unchanged."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .terrain import FAMILIES, Heightfield, write_model

KINDS = (*FAMILIES, "mixed")
PATCH = 64.0


def surface(kind, x, y, d, rng):
    px = np.mod(x + 12, 24) - 12
    hump = np.clip(7 - abs(px), 0, 4)
    ramp = hump * np.tan(np.deg2rad(30 * d))
    if kind == "flat":
        return np.zeros_like(x)
    if kind == "ramps":
        return ramp
    if kind == "stairs":
        return np.floor(hump / 0.75) * 0.40 * d
    if kind == "cross_slope":
        return (np.tan(np.deg2rad(25 * d)) * 24 / (2 * np.pi)) * np.sin(
            y * 2 * np.pi / 24
        )
    if kind == "rubble":
        a = gaussian_filter(rng.normal(size=x.shape), 1.3)
        return a / max(abs(a).max(), 1e-6) * 0.45 * d
    if kind == "blocks":
        nx = int(np.floor(x.max() / 1.8) - np.floor(x.min() / 1.8)) + 3
        ny = int(np.floor(y.max() / 1.8) - np.floor(y.min() / 1.8)) + 3
        a = rng.uniform(0.08, 0.60, size=(ny, nx)) * d
        ix = (np.floor(x / 1.8) - np.floor(x.min() / 1.8)).astype(int)
        iy = (np.floor(y / 1.8) - np.floor(y.min() / 1.8)).astype(int)
        return a[iy, ix] * ((np.mod(x, 1.8) < 1.2) & (np.mod(y, 1.8) < 1.2))
    if kind == "ridges":
        return 0.60 * d * np.maximum(
            0, np.cos(x * 2 * np.pi / 3)
        ) ** 4 + 0.12 * d * np.sin(y * 2 * np.pi / 4)
    if kind == "pits":
        return (
            -0.60
            * d
            * np.maximum(0, np.cos(x * 2 * np.pi / 4) * np.cos(y * 2 * np.pi / 4)) ** 3
        )
    if kind == "mixed":
        a = gaussian_filter(rng.normal(size=x.shape), 2.0)
        a /= max(abs(a).max(), 1e-6)
        return (
            0.7 * ramp
            + 0.2 * d * np.floor(hump / 0.9)
            + 0.25 * d * a
            + 0.20 * d * np.maximum(0, np.cos(y * 2 * np.pi / 3)) ** 4
        )
    raise ValueError(kind)


def make_atlas(seed=2026, difficulties=(0.3, 0.6, 1.0)):
    if len(difficulties) != 3:
        raise ValueError("Terrain reset expects three difficulty levels")
    hx = PATCH * len(KINDS) / 2
    hy = PATCH * 3 / 2
    spacing = 0.25
    xs = np.arange(round(hx * 2 / spacing) + 1) * spacing - hx
    ys = np.arange(round(hy * 2 / spacing) + 1) * spacing - hy
    out = np.full((len(ys), len(xs)), 4.0, dtype=np.float32)
    centers = []
    regions = []
    for level, d in enumerate(difficulties):
        for i, kind in enumerate(KINDS):
            cx = -hx + (i + 0.5) * PATCH
            cy = -hy + (level + 0.5) * PATCH
            ix = np.where(abs(xs - cx) <= PATCH / 2)[0]
            iy = np.where(abs(ys - cy) <= PATCH / 2)[0]
            x, y = np.meshgrid(xs[ix] - cx, ys[iy] - cy)
            blend = np.clip((PATCH / 2 - np.maximum(abs(x), abs(y))) / 4, 0, 1)
            blend = blend * blend * (3 - 2 * blend)
            out[np.ix_(iy, ix)] = (
                4
                + surface(
                    kind, x, y, d, np.random.default_rng(seed + i * 101 + level * 1009)
                )
                * blend
            )
            centers.append([cx, cy, i, level])
            regions.append(dict(kind=kind, difficulty=d, center=[cx, cy], level=level))
    out[[0, -1], :] = 0
    out[:, [0, -1]] = 0
    return Heightfield(out, 0.25, np.array(centers, dtype=np.float32), regions, seed)


def make_course(kind, seed=317, difficulty=1.0, large=True):
    hx, hy = (128.0, 64.0) if large else (40.0, 24.0)
    x, y = np.meshgrid(
        np.arange(round(2 * hx / 0.25) + 1) * 0.25 - hx,
        np.arange(round(2 * hy / 0.25) + 1) * 0.25 - hy,
    )
    z = 4 + surface(kind, x, y, difficulty, np.random.default_rng(seed))
    z[[0, -1], :] = 0
    z[:, [0, -1]] = 0
    return Heightfield(
        z.astype(np.float32),
        0.25,
        np.array([[0, 0, KINDS.index(kind), 0]], dtype=np.float32),
        [
            dict(
                kind=kind,
                difficulty=difficulty,
                center=[0, 0],
                level=0,
                parameters={
                    "flat": {},
                    "ramps": {"slope_deg": 30 * difficulty},
                    "stairs": {"step_m": 0.4 * difficulty, "tread_m": 0.75},
                    "cross_slope": {"max_slope_deg": 25 * difficulty},
                    "rubble": {"max_absolute_amplitude_m": 0.45 * difficulty},
                    "blocks": {"max_height_m": 0.6 * difficulty},
                    "ridges": {
                        "ridge_height_m": 0.6 * difficulty,
                        "lateral_amplitude_m": 0.12 * difficulty,
                    },
                    "pits": {"max_depth_m": 0.6 * difficulty},
                    "mixed": {
                        "ramp_component_scale": 0.7,
                        "noise_amplitude_m": 0.25 * difficulty,
                    },
                }[kind],
            )
        ],
        seed,
    )


def emit(field, path):
    path = write_model(field, Path(path))
    tree = ET.parse(path)
    for p in tree.getroot().find("default").findall("position"):
        p.set("kp", "9000")
        p.set("kv", "200")
        p.set("forcerange", "-5000 5000")
    for j in tree.getroot().iter("joint"):
        name = j.get("name", "")
        if name.endswith("_pitch"):
            j.set("range", "-.85 .85")
        elif name.endswith("_knee"):
            j.set("range", "-1.0 1.0")
    for a in tree.getroot().find("actuator"):
        if a.get("name", "").endswith("_pitch"):
            a.set("ctrlrange", "-.85 .85")
        elif a.get("name", "").endswith("_knee"):
            a.set("ctrlrange", "-1.0 1.0")
    ET.indent(tree)
    tree.write(path, encoding="unicode")
    return path
