"""Long-range mechanical pounce with articulated flight and landing recovery."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np


class LeapPhase(str, Enum):
    READY = "READY"
    CROUCH = "CROUCH"
    LAUNCH = "LAUNCH"
    AIRBORNE = "AIRBORNE"
    LANDING = "LANDING"
    COOLDOWN = "COOLDOWN"


def _ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


class LeapSkill:
    """Four-phase mechanical pounce controller with force and joint control.

    Operates at 30 Hz and outputs:
    - 6-DOF generalized external wrench ``wrench`` (fx, fy, fz, tx, ty, tz) for ``qfrc_applied``
    - 12-DOF joint bias ``joint_bias`` and ``blend`` factor
    """

    CROUCH_STEPS = 10  # settle the feet and compress the suspension
    LAUNCH_STEPS = 2  # eight 120 Hz hydraulic extension substeps
    MAX_AIR_STEPS = 120  # allow for downhill jumps
    MIN_AIR_STEPS = 8  # 0.27 s before touchdown detection activates
    LANDING_STEPS = 16  # 0.53 s fast impact absorption & balance recovery
    COOLDOWN_STEPS = 20  # 0.67 s recharge

    AIR_BLEND = 0.28
    PUSH_FORCE_SCALE = 7.0

    @property
    def compliance(self) -> float:
        """Relax after liftoff and restore load-bearing stiffness before contact."""
        if self.phase != LeapPhase.AIRBORNE:
            return 0.0
        return _ease((self.approach - 0.18) / 0.46)

    @property
    def command_gain(self):
        """Fade the requested gait back in during the last part of recovery."""
        if self.phase == LeapPhase.LANDING:
            if self.pursuit:
                return _ease((self.step_count - 5) / 7)
            return _ease((self.step_count - 9) / 7)
        return 0.0 if self.active else 1.0

    def _flight_legs(self, bias, vz, clearance, qpos, angular):
        """Let launch momentum carry each link, then extend for predicted contact."""
        if vz < 0.0:
            gap = max(0.0, clearance - 1.12)
            remaining = (vz + math.sqrt(vz * vz + 19.62 * gap)) / 9.81
            self.approach = min(self.approach, remaining)
        rise = _ease(vz / 9.0)
        fall = _ease(-vz / 8.0)
        crest = 1.0 - rise - fall
        for leg in range(4):
            front = leg < 2
            side = 1 if leg % 2 == 0 else -1
            reach = _ease(((0.70 if front else 0.58) - self.approach) / 0.44)
            # Unload each leg in response to extension, ascent and body rotation.
            _, hip, knee = qpos[7 + leg * 3 : 10 + leg * 3]
            folded = max(0.0, hip + knee - 0.46)
            pitch = np.clip(
                angular[1] * (1 if front else -1) - side * angular[0], -2, 2
            )
            sweep = (
                (-0.20 * rise + 0.15 * crest - 0.23 * fall)
                if front else (0.18 * rise - 0.19 * crest)
            )
            # Let the thigh lead. Fold the shank after it clears the body, then
            # open the front knees into the dive while the rear pair still tuck.
            lead = side * (1 if front else -1)
            tuck = _ease((10.5 - vz + lead * 0.8) / 4.5)
            strike = _ease(((2.8 if front else -2.0) - vz + lead * 0.9) / 4.2)
            if front:
                lift = -0.21 * rise - 0.075 * crest + 0.22 * strike
                bend = -0.13 + 0.64 * tuck - 0.97 * strike
            else:
                lift = -0.29 * crest - 0.12 * fall
                bend = -0.31 + 0.85 * tuck - 0.94 * strike
            if self.predator:
                # Trail the hind legs on takeoff, then reach forward on descent.
                extension = (0.32 if front else 0.70) * rise
                extension += (0.84 if front else 0.52) * strike
                bend -= extension
                lift += 0.28 * extension
            bias[3 * leg : 3 * leg + 3] = (
                (1 - reach) * (side * sweep - 0.09 * np.clip(angular[2], -2, 2))
                - side * reach * (0.52 if front else 0.15),
                (1 - reach) * (lift + 0.11 * pitch - 0.48 * folded)
                + reach * (0.15 if front else 0.20),
                (1 - reach) * (bend - 0.08 * pitch - 0.65 * folded)
                - reach * (0.46 if front else 0.23),
            )
        return self.AIR_BLEND

    def __init__(self, *, pursuit=False, predator=False, rough=False):
        self.rough = rough
        self.predator = predator
        self.pursuit = pursuit
        self.reset()

    @property
    def active(self) -> bool:
        return self.phase in (
            LeapPhase.CROUCH,
            LeapPhase.LAUNCH,
            LeapPhase.AIRBORNE,
            LeapPhase.LANDING,
        )

    @property
    def allow_high_jump(self) -> bool:
        return self.active

    def reset(self):
        self.approach = math.inf
        self.heading = None
        self.compression = np.zeros(4)
        self.motor_target = None
        self.pushing = False
        self.phase = LeapPhase.READY
        self.step_count = 0
        self.prev_vz = 0.0
        self.wait_steps = 0
        self.supported = 0

    def trigger(self) -> bool:
        if self.phase != LeapPhase.READY:
            return False
        self.reset()
        self.phase = LeapPhase.CROUCH
        return True

    def hud_label(self) -> str:
        if self.phase == LeapPhase.READY:
            return "LEAP READY [Space]"
        if self.phase == LeapPhase.COOLDOWN:
            pct = int(100 * self.step_count / self.COOLDOWN_STEPS)
            return f"LEAP RECHARGE {pct}%"
        return f"LEAP {self.phase.value}"

    def step(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ground_z: float | None = None,
        *,
        support_force: float = 0.0,
        foot_loads: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Advance state machine by one 30 Hz step and return (wrench6, joint_bias12, bias_blend)."""
        wrench = np.zeros(6, dtype=np.float32)
        bias = np.zeros(12, dtype=np.float32)
        blend = 0.0

        self.motor_target = None
        self.pushing = False
        if self.phase == LeapPhase.READY:
            return wrench, bias, blend

        qw, qx, qy, qz = float(qpos[3]), float(qpos[4]), float(qpos[5]), float(qpos[6])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        fx_dir, fy_dir = math.cos(yaw), math.sin(yaw)

        self.step_count += 1
        vz = float(qvel[2])

        if self.rough and self.phase in (LeapPhase.CROUCH, LeapPhase.LAUNCH):
            # Body-frame attitude damping while the feet find different heights.
            tilt = np.array([2 * (qy * qz + qw * qx), 2 * (qw * qy - qx * qz)])
            wrench[3:5] = np.clip(-3500 * tilt - 850 * qvel[3:5], -3000, 3000)
            wrench[5] = np.clip(-550 * qvel[5], -1600, 1600)
            if self.phase == LeapPhase.CROUCH:
                wrench[:2] = np.clip(-450 * qvel[:2], -1800, 1800)
                loaded = (
                    foot_loads is not None and np.count_nonzero(foot_loads > 75) >= 2
                )
                self.supported = self.supported + 1 if loaded else 0
                self.motor_target = qpos[7:].copy()
                self.motor_target[1::3] -= 0.055
                if foot_loads is not None:
                    self.motor_target[1::3] += np.where(foot_loads < 75, 0.14, 0.0)
                if self.step_count >= 4 and self.supported and qw * qw + qz * qz > 0.87:
                    self.heading = yaw
                    self.phase = LeapPhase.LAUNCH
                    self.step_count = 0
                elif self.step_count >= 16:
                    self.reset()
                return wrench, bias, blend
            # Short, contact-armed assist closes the velocity deficit after leg thrust.
            # Never apply the flat-ground full torque stroke against a single high foot.
            self.pushing = True
            if self.step_count == 1:
                self.initial = qpos[7:].copy()
            self.motor_target = self.initial.copy()
            self.motor_target[1::3] += 0.38
            self.motor_target[2::3] -= 0.21
            desired = np.array(
                [10.6 * math.cos(self.heading), 10.6 * math.sin(self.heading), 12.6]
            )
            wrench[:3] = np.clip(
                (desired - qvel[:3]) * 160 * 30 / (5 - self.step_count),
                [-12000, -12000, -5000],
                [16000, 16000, 20500],
            )
            wrench[2] += 1570
            if self.step_count >= 4:
                self.phase = LeapPhase.AIRBORNE
                self.step_count = 0
                self.prev_vz = vz
            return wrench, bias, blend

        if self.phase == LeapPhase.LAUNCH and self.pursuit and self.step_count == 1:
            # At sprint speed a fixed wind-up can expire mid-stride. Wait for
            # the suspension to load before spending the two extension ticks.
            loaded = foot_loads is None or np.count_nonzero(foot_loads > 80) >= (
                4 if self.predator else 3
            )
            low = ground_z is None or qpos[2] - ground_z < 0.74
            if self.wait_steps < 8 and not (loaded and low and vz > -1.9):
                self.wait_steps += 1
                self.step_count = 0
                self.heading = yaw
                self.motor_target = np.tile([0.0, -0.175, 0.04], 4)
                return wrench, bias, blend

        if self.phase == LeapPhase.CROUCH:
            if self.step_count == 1:
                self.initial = qpos[7:].copy()
            tuck = np.tile([0.0, -0.175, 0.04], 4)
            self.motor_target = self.initial + (tuck - self.initial) * _ease(
                self.step_count / 8
            )
            if self.step_count >= self.CROUCH_STEPS:
                self.phase = LeapPhase.LAUNCH
                self.heading = yaw
                self.step_count = 0

        elif self.phase == LeapPhase.LAUNCH:
            # Push feet down and backwards using joint motors only. No root impulse.
            self.pushing = True
            self.motor_target = np.array(
                [
                    0.61,
                    0.28,
                    0.47,
                    -0.61,
                    0.28,
                    0.47,
                    0.66,
                    0.62,
                    -0.37,
                    -0.66,
                    0.62,
                    -0.37,
                ]
            )
            if self.step_count >= self.LAUNCH_STEPS:
                self.phase = LeapPhase.AIRBORNE
                self.step_count = 0
                self.prev_vz = vz
                self.approach = math.inf

        elif self.phase == LeapPhase.AIRBORNE:
            # MuJoCo free-joint angular velocity and torque are body-local.
            # Rotate desired up by the inverse quaternion before taking Z x up.
            # Pitch into the strike, then level out before the feet take load.
            dive = _ease(-vz / 4.0) * (1.0 - _ease((-vz - 5.0) / 4.0))
            lean = -0.04 + (0.40 if self.pursuit else 0.28) * dive
            des_up = np.array([lean * fx_dir, lean * fy_dir, 1.0], dtype=np.float32)
            des_up /= np.linalg.norm(des_up)
            axis = qpos[4:7]
            t = 2.0 * np.cross(axis, des_up)
            local_up = des_up - qw * t + np.cross(axis, t)
            wrench[3] = float(
                np.clip(-900.0 * local_up[1] - 520.0 * qvel[3], -1600.0, 1600.0)
            )
            wrench[4] = float(
                np.clip(900.0 * local_up[0] - 520.0 * qvel[4], -1600.0, 1600.0)
            )
            yaw_error = (
                math.remainder(self.heading - yaw, math.tau)
                if self.heading is not None
                else 0.0
            )
            wrench[5] = float(np.clip(1200 * yaw_error - 820 * qvel[5], -1900, 1900))

            rel_z = (
                (float(qpos[2]) - ground_z) if ground_z is not None else float(qpos[2])
            )
            blend = self._flight_legs(bias, vz, rel_z, qpos, qvel[3:6])

            if foot_loads is not None:
                support_force = max(support_force, float(foot_loads.sum()))
            landed_height = rel_z < 1.35 and vz > -1.5 and self.prev_vz < -1.2
            landed_impact = (
                self.prev_vz < -1.2 and vz - self.prev_vz > 2.5 and rel_z < 1.85
            )
            if self.step_count >= self.MIN_AIR_STEPS and (
                (support_force > 80.0 and self.prev_vz < 0.0)
                or landed_height
                or landed_impact
                or self.step_count >= self.MAX_AIR_STEPS
            ):
                self.phase = LeapPhase.LANDING
                self.step_count = 1  # brake on this very control tick
            self.prev_vz = vz

        if self.phase == LeapPhase.LANDING:
            u = (self.step_count - 1) / (self.LANDING_STEPS - 1)
            damping = 1.0 - _ease((u - 0.55) / 0.45)
            # Each foot yields under its own load. Unloaded legs keep reaching.
            loads = np.full(4, support_force / 4) if foot_loads is None else foot_loads
            self.compression = np.maximum(
                self.compression * 0.78, np.clip(loads / 4500, 0, 1)
            )
            legs = bias.reshape(4, 3)
            legs[:, 0] = (0.08, -0.08, -0.08, 0.08) * self.compression
            legs[:, 1] = 0.12 - 0.56 * self.compression
            legs[:, 2] = -0.16 + 0.64 * self.compression
            blend = 0.44 * damping
            wrench[:2] = (
                -qvel[:2]
                * min(1350.0, 5400.0 / max(0.01, math.hypot(*qvel[:2])))
                * damping
            )
            wrench[2] = -min(3800.0, 1300.0 * max(vz, 0.0)) * damping
            # Body-frame vertical restores roll and pitch without steering yaw.
            tilt = np.array([2 * (qy * qz + qw * qx), 2 * (qw * qy - qx * qz)])
            wrench[3:5] = (
                np.clip(-5700 * tilt - 1200 * qvel[3:5], -3500, 3500) * damping
            )
            wrench[5] = np.clip(-540 * qvel[5], -1400, 1400) * damping
            if self.step_count >= self.LANDING_STEPS:
                self.phase = LeapPhase.COOLDOWN
                self.step_count = 0

        elif self.phase == LeapPhase.COOLDOWN:
            if self.step_count >= self.COOLDOWN_STEPS:
                self.phase = LeapPhase.READY
                self.step_count = 0

        return wrench, bias, blend


class JointOnlyLeap(LeapSkill):
    """Experimental flat-ground jump. Only joint actuators provide control."""

    # Keep this a short hop rather than reproducing the assisted jump range.
    PUSH_FORCE_SCALE = 0.85

    @property
    def command_gain(self):
        # Don't resume locomotion while the body is still settling after impact.
        if self.phase == LeapPhase.COOLDOWN:
            return _ease((self.step_count - 5) / 12)
        return 0.0 if self.active else 1.0

    def step(self, qpos, qvel, ground_z=None, *, support_force=0.0, foot_loads=None):
        wrench, bias, blend = super().step(
            qpos, qvel, ground_z, support_force=support_force, foot_loads=foot_loads
        )
        wrench.fill(0.0)
        return wrench, bias, blend


class AppliedForceAudit:
    """Fail closed if a gameplay-applied force reaches the articulated body."""

    def __init__(self, env):
        import warp as wp

        self.generalized = wp.to_torch(env.mjw_data.qfrc_applied)
        self.cartesian = wp.to_torch(env.mjw_data.xfrc_applied)
        self.samples = 0

    def check(self):
        import torch

        # Inspect all applied DOFs and bodies, not just the free joint / chassis:
        # an external force on a limb could otherwise launch or stabilize the root.
        if (
            torch.count_nonzero(self.generalized).item()
            or torch.count_nonzero(self.cartesian).item()
        ):
            raise RuntimeError("Joint-only leap received an externally applied force")
        self.samples += 1


class FootLoads:
    """Sum solved normal contact forces by foot in FL, FR, RL, RR order."""

    def __init__(self, robot):
        import mujoco

        self.robot = robot
        self.ids = np.array(
            [
                mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, leg + "_foot")
                for leg in ("fl", "fr", "rl", "rr")
            ]
        )

    def read(self):
        if hasattr(self.robot, "mjw_data"):
            return self.robot.leap_samples[:, 37:41].cpu().numpy().max(axis=0)
        else:
            import mujoco

            data = self.robot.data
            pairs = data.contact.geom
            forces = np.zeros((data.ncon, 6))
            for i in range(data.ncon):
                mujoco.mj_contactForce(self.robot.model, data, i, forces[i])
            normal = forces[:, 0]
        return np.array(
            [
                normal[(pairs == foot).any(axis=1)].sum() if foot >= 0 else 0.0
                for foot in self.ids
            ]
        )


class FlightServos:
    """Soften the live model's position motors and drive strokes with joint torque."""

    def __init__(self, gain, bias, angles, limits, force_range=None):
        self.force_range = force_range
        self.rest_range = force_range.clone() if force_range is not None else None
        self.angles = angles
        self.negative_limits = gain.new_tensor(-limits[:, 0].copy())
        self.limits = gain.new_tensor(limits[:, 1].copy())
        self.gain = gain[..., 0]
        self.bias = bias[..., :3]
        self.rest_gain = self.gain.clone()
        self.rest_bias = self.bias.clone()
        self.drive = gain.new_tensor([310.0, 390.0, 220.0]).repeat(gain.shape[-2] // 3)
        self.active = False

    @classmethod
    def from_warp(cls, env):
        import warp as wp

        model = env.mjw_model
        return cls(
            wp.to_torch(model.actuator_gainprm),
            wp.to_torch(model.actuator_biasprm),
            env.qpos[0, 7:],
            env.model.jnt_range[1:],
            wp.to_torch(model.actuator_forcerange),
        )

    @classmethod
    def from_mujoco(cls, tripod):
        import torch

        model = tripod.model
        return cls(
            torch.from_numpy(model.actuator_gainprm),
            torch.from_numpy(model.actuator_biasprm),
            torch.from_numpy(tripod.data.qpos[7:]),
            model.jnt_range[1:],
            torch.from_numpy(model.actuator_forcerange),
        )

    def restore(self):
        if self.active:
            self.gain.copy_(self.rest_gain)
            self.bias.copy_(self.rest_bias)
            if self.force_range is not None:
                self.force_range.copy_(self.rest_range)
            self.active = False

    def apply_policy(self, skill, bias, blend, action, scale):
        if not blend and skill.motor_target is None:
            self.restore()
            return
        stroke = action.new_tensor(bias)
        self.apply(skill, stroke)
        if blend:
            action.lerp_(stroke.unsqueeze(0) / max(scale, 1e-4), blend)

    def apply(self, skill, stroke, indices=None):
        if skill.motor_target is None:
            self.update(skill.compliance, stroke)
            if self.active and skill.step_count <= 4:
                # Dissipate the peak extension speed without pinning joint angles.
                self.bias[..., 2].copy_(
                    self.rest_bias[..., 2] * (2.15 - 0.44 * skill.step_count)
                )
            return
        self.active = True
        target = skill.motor_target if indices is None else skill.motor_target[indices]
        kp, kd = (44800, 830) if skill.pushing else (9000, 200)
        if skill.pushing and skill.pursuit:
            # Seat the pads first, then deliver the main stroke against the ground.
            kp = 11200 if skill.step_count == 1 else 56000
            if skill.rough:
                kp, kd = 10500, 260
        self.gain.zero_()
        self.bias[..., 0].copy_(self.gain.new_tensor(target * kp))
        self.bias[..., 1].fill_(-kp)
        self.bias[..., 2].fill_(-kd)
        if skill.pushing:
            self.force_range.copy_(self.rest_range * skill.PUSH_FORCE_SCALE)

    def update(self, compliance, stroke):
        if compliance <= 0:
            self.restore()
            return
        self.active = True
        if self.force_range is not None:
            self.force_range.copy_(self.rest_range)
        # MuJoCo affine motor force = kp * (ctrl - angle) - kv * velocity + torque.
        # Keep both sides of the spring matched so changing gains cannot kick a leg.
        stiffness = 1.0 - 0.985 * compliance
        self.gain.copy_(self.rest_gain * stiffness)
        self.bias[..., 1].copy_(self.rest_bias[..., 1] * stiffness)
        self.bias[..., 2].copy_(self.rest_bias[..., 2] * (1.0 - 0.70 * compliance))
        # Extension and flexion have different end stops.
        limits = self.negative_limits.where(self.angles < 0, self.limits)
        margin = (self.angles.abs() / limits - 0.75).clamp_min(0.0)
        torque = self.drive * stroke - 3800.0 * margin.square() * self.angles.sign()
        self.bias[..., 0].copy_(self.rest_bias[..., 0] + torque * compliance)
