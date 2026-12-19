"""Tests for 3D oriented-box (OBB) and dynamic sphere raycasting in cloud.py."""

import math

import mujoco
import torch
import warp as wp

from instantmimic.envs.leaper.cloud import extract_scene_obbs, scan_3d


def test_extract_scene_obbs_handles_rotated_boxes():
    xml = """
    <mujoco>
      <worldbody>
        <geom name="rot_wall" type="box" pos="3 0 1" size="0.5 2.0 1.0" euler="0 0 45" contype="1" conaffinity="1"/>
        <geom name="overhang" type="box" pos="2 0 3.0" size="1.5 1.5 0.2" contype="1" conaffinity="1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    obbs = extract_scene_obbs(model)
    assert obbs.shape == (2, 15)
    c45 = math.cos(math.pi / 4.0)
    s45 = math.sin(math.pi / 4.0)
    assert abs(float(obbs[0, 3]) - c45) < 1e-4
    assert abs(float(obbs[0, 4]) - s45) < 1e-4


def test_scan_3d_detects_rotated_obb_and_dynamic_sphere():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wp.init()
    xml = """
    <mujoco>
      <worldbody>
        <geom name="rot_wall" type="box" pos="3 0 1.2" size="0.4 2.0 1.2" euler="0 0 45" contype="1" conaffinity="1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    obbs = torch.as_tensor(extract_scene_obbs(model), device=device, dtype=torch.float32)
    spheres = torch.tensor([[0.0, 3.0, 1.2, 0.6]], device=device, dtype=torch.float32)

    qpos = torch.zeros((1, 19), device=device, dtype=torch.float32)
    qpos[0, 2] = 1.2  # root z
    qpos[0, 3] = 1.0  # identity quat w
    steps = torch.zeros(1, dtype=torch.int64, device=device)
    heights = torch.zeros((8, 8), device=device, dtype=torch.float32)
    cache = torch.zeros((1, 512, 4), device=device, dtype=torch.float32)

    wp.launch(
        scan_3d,
        (1, 32),
        inputs=[
            wp.from_torch(qpos),
            wp.from_torch(steps),
            wp.from_torch(heights),
            20.0,
            20.0,
            1.0,
            wp.from_torch(obbs),
            wp.from_torch(spheres),
            wp.from_torch(cache),
        ],
    )
    hits = cache[0, :32]
    valid = hits[hits[:, 3] > 0.5]
    assert valid.shape[0] > 0
    # Forward ray (j=0 -> +x) should hit rotated wall around x ~ 2.43m.
    assert float(hits[0, 3]) == 1.0
    assert 2.2 < float(hits[0, 0]) < 2.8
    # Left ray (j=2 -> +y) should hit dynamic sphere at y = 3.0 - 0.6 = 2.4m.
    assert float(hits[2, 3]) == 1.0
    assert abs(float(hits[2, 1]) - 2.4) < 0.05
