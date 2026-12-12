"""Display-only terrain tiles: exact near surface, 1m far LOD.

The trained simulator keeps the original full-resolution collision heightfield.
Models are compiled once and reused; runtime selection only changes geom groups.
"""

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

REGISTRY = {}


def build(path):
    path = Path(path).resolve()
    source = mujoco.MjModel.from_xml_path(str(path))
    nr, nc = int(source.hfield_nrow[0]), int(source.hfield_ncol[0])
    hx, hy, height, _ = source.hfield_size[0]
    grid = source.hfield_data.reshape(nr, nc) * height
    spacing = 2 * hx / (nc - 1)
    tree = ET.parse(path)
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir = (path.parent / compiler.get("meshdir", "")).resolve()
    compiler.set("meshdir", "")
    assets = root.find("asset")
    for node in list(assets):
        if node.tag == "hfield":
            assets.remove(node)
        elif node.tag == "mesh" and node.get("file"):
            node.set("file", str((meshdir / node.get("file")).resolve()))
    world = root.find("worldbody")
    for node in list(world):
        if node.tag == "geom" and node.get("type") == "hfield":
            world.remove(node)
    blobs = {}
    centers = []
    names = []
    cells = max(4, round(8 / spacing))
    number = 0
    for row in range(0, nr - 1, cells):
        for col in range(0, nc - 1, cells):
            stop_r = min(row + cells, nr - 1)
            stop_c = min(col + cells, nc - 1)
            center = [
                -hx + (col + stop_c) * spacing / 2,
                -hy + (row + stop_r) * spacing / 2,
            ]
            for level, stride in [("fine", 1), ("coarse", 4)]:
                rows = np.unique(np.r_[np.arange(row, stop_r + 1, stride), stop_r])
                cols = np.unique(np.r_[np.arange(col, stop_c + 1, stride), stop_c])
                block = grid[np.ix_(rows, cols)]
                low = float(block.min())
                span = max(float(block.max()) - low, 0.001)
                values = ((block - low) / span).astype("<f4")
                name = f"visual_tile_{number}_{level}"
                file = name + ".bin"
                blobs[file] = struct.pack("<ii", *values.shape) + values.tobytes()
                ET.SubElement(
                    assets,
                    "hfield",
                    name=name,
                    file=file,
                    size=f"{(stop_c - col) * spacing / 2} {(stop_r - row) * spacing / 2} {span} 4",
                )
                ET.SubElement(
                    world,
                    "geom",
                    name=name,
                    type="hfield",
                    hfield=name,
                    pos=f"{center[0]} {center[1]} {low}",
                    contype="0",
                    conaffinity="0",
                    mass="0",
                    material="terrain_mat",
                    group="5",
                )
            names.append((f"visual_tile_{number}_fine", f"visual_tile_{number}_coarse"))
            centers.append(center)
            number += 1
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"), assets=blobs
    )
    fine = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p[0]) for p in names]
    )
    coarse = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p[1]) for p in names]
    )
    REGISTRY[id(model)] = dict(
        fine=fine, coarse=coarse, centers=np.array(centers), anchor=None
    )
    return model


def update(model, q):
    record = REGISTRY.get(id(model))
    if record is None:
        return
    center = np.asarray(q[:2])
    if record["anchor"] is not None and np.linalg.norm(center - record["anchor"]) < 1.0:
        return
    near = np.linalg.norm(record["centers"] - center, axis=1) < 22.0
    model.geom_group[record["fine"]] = np.where(near, 0, 5)
    model.geom_group[record["coarse"]] = np.where(near, 5, 0)
    record["anchor"] = center.copy()


def release(model):
    REGISTRY.pop(id(model), None)
