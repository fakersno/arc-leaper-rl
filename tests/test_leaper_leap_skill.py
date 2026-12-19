from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import pytest
import torch
import warp as wp
from omegaconf import open_dict

from instantmimic.envs.leaper.leap_skill import (
    FlightServos,
    FootLoads,
    LeapPhase,
    LeapSkill,
)
from instantmimic.play.config import load_artifact_playback_runtime
from instantmimic.play.setup import build_playback_agent_runtime


def test_pursuit_waits_for_loaded_feet_before_extension():
    skill = LeapSkill(pursuit=True)
    skill.trigger()
    q = np.zeros(19)
    q[2:4] = [0.7, 1.0]
    v = np.zeros(18)
    for _ in range(skill.CROUCH_STEPS + 2):
        skill.step(q, v, 0, foot_loads=np.array([500, 500, 0, 0]))
        assert not skill.pushing
    for _ in range(2):
        wrench, *_ = skill.step(q, v, 0, foot_loads=np.array([500, 500, 500, 0]))
        assert skill.pushing
        assert not wrench.any()


def test_leap_skill_state_machine():
    skill = LeapSkill()
    assert skill.phase == LeapPhase.READY
    assert skill.trigger() is True
    assert skill.trigger() is False  # cannot retrigger while active

    qpos = np.zeros(19, dtype=np.float32)
    qpos[2] = 1.12
    qpos[3] = 1.0  # identity quat (w=1)
    qvel = np.zeros(18, dtype=np.float32)

    phases_seen = []
    for _ in range(LeapSkill.CROUCH_STEPS + LeapSkill.LAUNCH_STEPS):
        wrench, bias, blend = skill.step(qpos, qvel, ground_z=0.0)
        phases_seen.append(skill.phase)
    assert LeapPhase.LAUNCH in phases_seen
    assert skill.phase == LeapPhase.AIRBORNE

    # Simulate landing
    qvel[2] = -2.0
    for _ in range(LeapSkill.MIN_AIR_STEPS):
        skill.step(qpos, qvel, ground_z=0.0)
    qvel[2] = 0.0
    qpos[2] = 1.15
    skill.step(qpos, qvel, ground_z=0.0)
    assert skill.phase == LeapPhase.LANDING


def test_flight_responds_to_state_not_clock():
    skill = LeapSkill()
    skill.phase = LeapPhase.AIRBORNE
    q, v = np.zeros(19), np.zeros(18)
    q[3], q[2], v[2] = 1.0, 10.0, 6.0
    _, first, blend = skill.step(q, v)
    for _ in range(20):
        _, pose, _ = skill.step(q, v)
        np.testing.assert_array_equal(pose, first)
    assert blend == 0.28
    q[8:10] = 0.55
    _, folded, _ = skill.step(q, v)
    assert folded[1] < first[1] and folded[2] < first[2]
    np.testing.assert_array_equal(folded[3:], first[3:])
    q[2], v[2] = 2.0, -10
    _, reach, _ = skill.step(q, v)
    assert skill.compliance == 0
    assert np.all(reach[2::3] < -0.2)


def test_front_knees_open_before_rear_knees():
    skill = LeapSkill()
    skill.phase = LeapPhase.AIRBORNE
    q, v = np.zeros(19), np.zeros(18)
    q[2:4] = [10, 1]
    v[2] = -2.0
    _, bias, _ = skill.step(q, v)
    knees = bias[2::3]
    assert max(knees[:2]) < 0 < min(knees[2:])
    assert knees[0] < knees[1]


def test_leg_push_and_independent_impact_absorption():
    skill = LeapSkill()
    skill.trigger()
    q, v = np.zeros(19), np.zeros(18)
    q[3] = 1
    for _ in range(skill.CROUCH_STEPS):
        force, _, _ = skill.step(q, v)
        assert not force.any()
    crouch = skill.motor_target.copy()
    for _ in range(skill.LAUNCH_STEPS):
        force, _, _ = skill.step(q, v)
        assert not force.any()
        assert np.all(skill.motor_target[1::3] > crouch[1::3])
    assert skill.phase == LeapPhase.AIRBORNE
    q[2], v[2] = 2.0, -11.0
    for _ in range(skill.MIN_AIR_STEPS):
        skill.step(q, v)
    v[:2], v[3:5] = (13, -4), (2, -1)
    gains = []
    for i in range(16):
        loads = np.roll([4500.0, 0.0, 0.0, 0.0], i)
        force, bias, blend = skill.step(q, v, support_force=4500, foot_loads=loads)
        gains.append(skill.command_gain)
        if i == 0:
            assert skill.phase == LeapPhase.LANDING
            assert force[:2] @ v[:2] < 0 and force[3:5] @ v[3:5] < 0
            assert blend > 0 and bias[2] > 0 and np.all(bias[5::3] < 0)
        if i == 1:
            assert bias[5] > bias[2] > bias[8]
    assert gains[0] == 0 and gains[-1] == 1 and min(np.diff(gains)) >= 0
    assert skill.phase == LeapPhase.COOLDOWN
    assert blend == 0 and not force.any()


def test_airborne_correction_is_independent_of_heading():
    skill = LeapSkill()
    skill.phase = LeapPhase.AIRBORNE
    qpos = np.zeros(19)
    qpos[2] = 6.0
    # Same nose-down pitch at four different world headings.
    c, s = np.cos(0.1), np.sin(0.1)
    for yaw in (0, np.pi / 2, np.pi, -np.pi / 2):
        a, b = np.cos(yaw / 2), np.sin(yaw / 2)
        qpos[3:7] = (a * c, -b * s, a * s, b * c)
        wrench, _, _ = skill.step(qpos, np.zeros(18))
        expected = -900 * np.sin(0.2 + np.arctan(0.04))
        np.testing.assert_allclose(wrench[3:], [0, expected, 0], atol=1e-4)


def test_flight_motor_release_and_reset():
    gain = torch.zeros(1, 12, 10)
    bias = torch.zeros_like(gain)
    gain[..., 0] = 9000
    bias[..., 1:3] = torch.tensor([-9000, -200])
    original = gain.clone(), bias.clone()
    angles = torch.zeros(12)
    motors = FlightServos(gain, bias, angles, np.tile([-1.0, 1.0], (12, 1)))
    motors.update(1.0, torch.ones(12))
    assert torch.all(gain[..., 0] < 0.1 * original[0][..., 0])
    torch.testing.assert_close(gain[..., 0], -bias[..., 1])
    assert torch.all(bias[..., 0] > 0)
    angles[0] = 0.95
    motors.update(1.0, torch.zeros(12))
    assert bias[0, 0, 0] < 0
    motors.restore()
    torch.testing.assert_close((gain, bias), original)


@pytest.mark.cuda
def test_leap_skill_physics_pounce():
    ckpt = Path("data/leaper/policies/arc_beast/checkpoints/agent_iter_150.pt")
    if not ckpt.is_file():
        pytest.skip("arc_beast checkpoint not present")
    artifact = load_artifact_playback_runtime(ckpt, num_envs=1, use_cuda_graph=True)
    cfg = artifact.execution_config.env.copy()
    with open_dict(cfg):
        cfg.sim.mjcf_path = str(Path("data/leaper/terrain/live_flat.xml").resolve())
        cfg.terrain_family = 0
        cfg.episode_length_s = 60.0
        cfg.pounce_prob = 0.0
        cfg.record_leap = True
    env = gym.make(artifact.semantic_config.task, cfg=cfg, render_mode=None)
    try:
        raw = env.unwrapped
        raw.set_spawn(-9.0, 0.0, 0.0)
        raw.set_command(1.5, 0.0)
        obs, _ = env.reset()
        action = torch.zeros((1, 12), device=raw.device)
        agent = build_playback_agent_runtime(
            cfg=artifact.semantic_config,
            env=env,
            checkpoint_path=ckpt,
            environment_cfg=cfg,
        ).agent

        # Warm up CUDA graph with allow_high_jump=False (matches play_leaper_live.py)
        for _ in range(10):
            raw.allow_high_jump = False
            raw.set_command(1.5, 0.0)
            raw._get_observations()
            agent.policy_mean_into(obs["policy"], action)
            obs, _, done, truncated, _ = env.step(action)
            assert not done.item()

        skill = LeapSkill()
        skill.trigger()
        liftoff = touchdown = recovery = None
        max_z = 0.0
        airborne_joints = []
        motors = FlightServos.from_warp(raw)
        sensors = FootLoads(raw)
        push_loads = []
        feet = []
        data = mujoco.MjData(raw.model)
        foot_ids = [
            raw.model.geom(f"{leg}_foot").id for leg in ("fl", "fr", "rl", "rr")
        ]
        for _ in range(
            120
        ):  # ~4.0s: crouch + launch + long airborne + landing + recovery walk
            raw.allow_high_jump = skill.allow_high_jump
            q_np = raw.qpos[0].cpu().numpy()
            v_np = raw.qvel[0].cpu().numpy()
            ground_z = float(raw.terrain_state[0, 0].item())
            support = wp.to_torch(raw.mjw_data.qfrc_constraint)[0, 2].item()
            loads = sensors.read()
            if (
                skill.phase == LeapPhase.AIRBORNE
                and support <= 80
                and loads.sum() <= 80
                and liftoff is None
            ):
                liftoff = q_np[:3].copy()
            wrench, bias, blend = skill.step(
                q_np, v_np, ground_z=ground_z, support_force=support, foot_loads=loads
            )
            if skill.pushing:
                assert not wrench.any()
            if skill.phase == LeapPhase.LANDING and touchdown is None:
                assert max(support, loads.sum()) > 80
                touchdown = q_np[:3].copy()
            if skill.phase == LeapPhase.AIRBORNE and blend == skill.AIR_BLEND:
                airborne_joints.append(q_np[7:].copy())
            if skill.compliance == 1.0 and skill.step_count >= 11:
                # Remove translation and chassis rotation from the measured sweep.
                data.qpos[:] = q_np
                mujoco.mj_fwdPosition(raw.model, data)
                feet.append(
                    (data.geom_xpos[foot_ids] - q_np[:3]) @ data.xmat[1].reshape(3, 3)
                )
            qfrc = wp.to_torch(raw.mjw_data.qfrc_applied)
            qfrc[0, :6] = torch.as_tensor(wrench, device=raw.device, dtype=qfrc.dtype)
            raw.set_command(1.5 * skill.command_gain, 0.0)
            raw._get_observations()
            agent.policy_mean_into(obs["policy"], action)
            motors.apply_policy(skill, bias, blend, action, float(raw.cfg.action_scale))
            obs, _, done, truncated, _ = env.step(action)
            if skill.pushing:
                push_loads.append(sensors.read())
            assert not done.item(), "Leaper fell or terminated during pounce"
            max_z = max(max_z, float(raw.qpos[0, 2].item()))

            if skill.phase == LeapPhase.COOLDOWN and recovery is None:
                recovery = raw.qpos[0].cpu().numpy()
                assert np.linalg.norm(raw.qvel[0, :2].cpu().numpy()) < 1.6
                assert np.linalg.norm(recovery[4:6]) < np.sin(np.deg2rad(6))

        assert liftoff is not None and touchdown is not None and recovery is not None
        dist_x = touchdown[0] - liftoff[0]
        max_z -= liftoff[2]
        assert len(airborne_joints) > 20
        assert np.all(np.max(push_loads, axis=0) > 500)
        assert not motors.active
        torch.testing.assert_close(motors.force_range, motors.rest_range)
        assert len(feet) > 30
        assert np.all(np.ptp(feet, axis=0)[:, 2] > 1.0)
        assert np.all(np.ptp(airborne_joints, axis=0)[2::3] > np.deg2rad(60))
        assert skill.phase in (LeapPhase.COOLDOWN, LeapPhase.READY)
        assert dist_x > 18.0, f"Expected long forward pounce > 18m, got {dist_x:.2f}m"
        assert max_z > 5.0, f"Expected peak height > 5.0m, got {max_z:.2f}m"
    finally:
        env.close()


def test_rough_leap_needs_support_and_times_out_without_launch():
    skill = LeapSkill(pursuit=True, predator=True, rough=True)
    skill.trigger()
    q = np.zeros(19)
    q[2:4] = [5.2, 1.0]
    for _ in range(16):
        wrench, *_ = skill.step(q, np.zeros(18), 4, foot_loads=np.array([500, 0, 0, 0]))
        assert not skill.pushing and wrench[2] == 0
    assert skill.phase == LeapPhase.READY
    assert skill.trigger()
    for _ in range(4):
        skill.step(q, np.zeros(18), 4, foot_loads=np.array([500, 0, 0, 500]))
    assert skill.phase == LeapPhase.LAUNCH
    for _ in range(4):
        wrench, *_ = skill.step(q, np.zeros(18), 4)
        assert skill.pushing and 0 < wrench[2] <= 22100
    assert skill.phase == LeapPhase.AIRBORNE
