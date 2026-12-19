"""Tests for 3D oriented-box (OBB) and dynamic sphere raycasting in cloud.py."""

import math
from pathlib import Path

import mujoco
import pytest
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


def test_zero_radius_spheres_are_ignored_and_env_updates_in_place():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wp.init()
    xml = """
    <mujoco>
      <worldbody>
        <geom name="wall" type="box" pos="4 0 1" size="0.5 2 1" contype="1" conaffinity="1"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    obbs = torch.as_tensor(extract_scene_obbs(model), device=device, dtype=torch.float32)
    # Inactive rows (r == 0) sit exactly on the ray axis and must not register hits.
    spheres = torch.zeros((4, 4), device=device, dtype=torch.float32)
    spheres[1] = torch.tensor([2.0, 0.0, 1.0, 0.0], device=device)
    qpos = torch.zeros((1, 19), device=device, dtype=torch.float32)
    qpos[0, 2] = 1.0
    qpos[0, 3] = 1.0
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
    hit = cache[0, 0]
    assert float(hit[3]) == 1.0
    assert abs(float(hit[0]) - 3.5) < 0.05  # wall at x=4 minus half extent 0.5


@pytest.mark.cuda
def test_env_set_cloud_spheres_updates_point_cloud():
    import gymnasium as gym
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    import instantmimic.envs.leaper  # noqa: F401

    with initialize_config_dir(version_base=None, config_dir=str(Path("config").resolve())):
        cfg = compose(config_name="leaper/indoor")
    with open_dict(cfg):
        cfg.env.scene.num_envs = 2
        cfg.env.cloud_3d = True
        cfg.env.cloud_sphere_capacity = 4
    env = gym.make(cfg.task, cfg=cfg.env)
    raw = env.unwrapped
    try:
        obs, _ = env.reset()
        assert raw.cloud_spheres.shape == (4, 4)
        spheres = torch.tensor(
            [[1.0, 2.0, 0.6, 0.4], [3.0, -1.0, 0.6, 0.4]], device=raw.device
        )
        raw.set_cloud_spheres(spheres)
        assert torch.allclose(raw.cloud_spheres[:2], spheres)
        assert float(raw.cloud_spheres[2:].abs().max()) == 0.0
        raw.set_cloud_spheres(torch.tensor([[2.0, 0.0, 0.5, 0.3]], device=raw.device))
        assert float(raw.cloud_spheres[1:].abs().max()) == 0.0
        raw.set_cloud_spheres(None)
        assert float(raw.cloud_spheres.abs().max()) == 0.0
        with pytest.raises(ValueError):
            raw.set_cloud_spheres(torch.zeros((5, 4), device=raw.device))
    finally:
        env.close()
