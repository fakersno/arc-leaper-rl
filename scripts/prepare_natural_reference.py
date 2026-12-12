"""Derive local reference controls from the bundled, licensed MimicKit walk."""

import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from hydra import compose, initialize_config_dir

from instantmimic.bootstrap import prepare_environment_runtime
from instantmimic.config.loader import load_semantic_config
from instantmimic.config.runtime_specs import mutable_environment_config

root = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "pyproject.toml").is_file()
)
prepare_environment_runtime()
with initialize_config_dir(config_dir=str(root / "config"), version_base="1.3"):
    cfg = compose(
        config_name="humanoid/imitation/walk_pd",
        overrides=["env.scene.num_envs=1", "agent.mini_batches=1"],
    )
env_cfg = mutable_environment_config(
    load_semantic_config(cfg), seed=42, log_dir=root / "workspaces/wasd"
)
env = gym.make(cfg.task, cfg=env_cfg, render_mode=None).unwrapped
model = env.model
q = env.motion_qpos.cpu().numpy().astype(np.float64)
ctrl = env.motion_ctrl.cpu().numpy().astype(np.float64)
print("REFERENCE", q.shape, ctrl.shape, "step", env.step_dt)
print("ROOT_RANGE", q[:, :3].min(0), q[:, :3].max(0))
speed = float(np.mean(env.motion_qvel.cpu().numpy()[:, 0]))
names = [
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(model.nu)
]
print("ACTUATORS", names)
march = ctrl.copy()
for side in ("right", "left"):
    hip = names.index(side + "_hip_y")
    knee = names.index(side + "_knee")
    ankle = names.index(side + "_ankle_y")
    march[:, hip] = -0.5 * march[:, knee]
    march[:, ankle] = -0.5 * march[:, knee]
foot_ids = np.array(
    [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, side + "_foot")
        for side in ("right", "left")
    ]
)


def sole_height(data, g):
    return (
        data.geom_xpos[g, 2]
        - np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g]
    )


def pose_from_controls(values):
    velocity = np.zeros(model.nv)
    for a, value in enumerate(values):
        j = model.actuator_trnid[a, 0]
        adr = model.jnt_dofadr[j]
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
            velocity[adr : adr + 3] += value * model.actuator_gear[a, :3]
        else:
            velocity[adr] = value
    pose = model.qpos0.copy()
    mujoco.mj_integratePos(model, pose, velocity, 1.0)
    return pose


data = mujoco.MjData(model)
march_q, feet_walk, feet_march = [], [], []
for i in range(len(q)):
    data.qpos[:] = q[i]
    mujoco.mj_forward(model, data)
    feet_walk.append([sole_height(data, int(g)) for g in foot_ids])
    pose = pose_from_controls(march[i])
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    pose[2] += 0.005 - min(sole_height(data, int(g)) for g in foot_ids)
    march_q.append(pose)
    data.qpos[:] = pose
    mujoco.mj_forward(model, data)
    feet_march.append([sole_height(data, int(g)) for g in foot_ids])
destination = root / "data/local/wasd_natural_reference.npz"
destination.parent.mkdir(parents=True, exist_ok=True)
np.savez(
    destination,
    controls=ctrl.astype(np.float32),
    march_controls=march.astype(np.float32),
    qpos=q.astype(np.float32),
    march_qpos=np.asarray(march_q, dtype=np.float32),
    foot_height=np.asarray(feet_walk, dtype=np.float32),
    march_foot_height=np.asarray(feet_march, dtype=np.float32),
    speed=np.float32(abs(speed)),
    dt=np.float32(env.step_dt),
)
(destination.parent / "wasd_natural_reference.json").write_text(
    json.dumps(
        {
            "source": "data/humanoid/motions/mimickit/humanoid_walk_sanitized.pkl",
            "license": "Apache-2.0; see data/humanoid/motions/mimickit/LICENSE",
            "derivative": "PD controls and an in-place stepping variant; original source preserved",
            "frames": len(q),
            "reference_forward_speed": speed,
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("SAVED", destination, "speed", speed)
print(
    "DATA_TYPES",
    {
        name: str(getattr(env.mjw_data, name).dtype)
        for name in ("geom_xpos", "geom_xmat", "actuator_length")
    },
)
print("FOOT_HEIGHT_RANGE", np.min(feet_walk, axis=0), np.max(feet_walk, axis=0))
env.close()
