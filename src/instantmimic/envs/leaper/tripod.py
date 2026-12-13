"""Three-leg recovery for the live viewer. SI units, body +X forward."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

LEGS = ("fl", "fr", "rl", "rr")


def foot_angles(radial, tangent, z):
    """Solve the two-link geometry in the hip yaw plane."""
    l1, l2 = math.hypot(0.9, 1.05), math.hypot(0.7, 2.05)
    reach = math.hypot(radial, tangent)
    cosine = (reach**2 + z**2 - l1**2 - l2**2) / (2 * l1 * l2)
    knee = -math.acos(max(-1, min(1, cosine)))
    hip = math.atan2(z, reach) - math.atan2(
        l2 * math.sin(knee), l1 + l2 * math.cos(knee)
    )
    rest = math.atan2(1.05, 0.9)
    return math.atan2(tangent, radial), rest - hip, math.atan2(-2.05, 0.7) - rest - knee


class Tripod:
    def __init__(self, path, missing, q, v):
        path = Path(path).resolve()
        root = ET.parse(path).getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str(path.parent / compiler.get("meshdir")))
        core = root.find(".//body[@name='core']")
        core.remove(core.find(f"body[@name='{missing}_hip']"))
        motors = root.find("actuator")
        for motor in list(motors):
            if motor.get("joint").startswith(missing + "_"):
                motors.remove(motor)
        self.model = mujoco.MjModel.from_xml_string(
            ET.tostring(root, encoding="unicode")
        )
        self.data = mujoco.MjData(self.model)
        self.missing = missing
        self.indices = [i for i in range(12) if i // 3 != LEGS.index(missing)]
        self.keep = np.r_[:7, np.array(self.indices) + 7]
        self.reset(q, v)

    def reset(self, q, v):
        mujoco.mj_resetData(self.model, self.data)
        missing = self.missing
        self.data.qpos[:] = q[self.keep]
        self.data.qvel[:] = v[np.r_[:6, np.array(self.indices) + 6]]
        self.start = self.data.qpos[7:].copy()
        self.angles = [
            math.atan2(*self.model.body(k + "_hip").pos[1::-1])
            for k in LEGS
            if k != missing
        ]
        self.phase = 0.0
        self.speed = 0.0
        self.turn = 0.0
        self.lift = 0.0
        mujoco.mj_forward(self.model, self.data)

    def show_leg(self, model, visible):
        for i in range(model.ngeom):
            if model.geom(i).name.startswith(f"visual_{self.missing}_"):
                model.geom_group[i] = 1 if visible else 5

    def step(self, forward, turn, assist=True):
        d, m = self.data, self.model
        dt = m.opt.timestep
        for _ in range(round(1 / (30 * dt))):
            rot = d.xmat[1].reshape(3, 3)
            # Free joint angular velocity is local. Apply only a world-space couple.
            torque = 16000 * np.cross(rot[:, 2], [0, 0, 1]) - 1500 * (rot @ d.qvel[3:6])
            torque[2] = 4500 * (self.turn - (rot @ d.qvel[3:6])[2])
            d.xfrc_applied[1, 3:] = np.clip(torque, -3800, 3800) if assist else 0
            # Gradually unload the remaining feet after losing a support point.
            self.speed += max(-3 * dt, min(3 * dt, forward - self.speed))
            self.turn += max(-2 * dt, min(2 * dt, turn - self.turn))
            rate = min(1.0, abs(self.speed) + 3 * abs(self.turn))
            self.lift += max(-6 * dt, min(6 * dt, rate - self.lift))
            frequency = 1.35 + 0.30 * rate
            self.phase = (self.phase + dt * frequency) % 1.0
            local = rot.T @ d.qvel[:3]
            vx = (
                1.15 * self.speed
                + max(-0.35, min(0.35, 0.32 * (self.speed - local[0]))) * rate
            )
            vy = max(-0.25, min(0.25, -0.38 * local[1])) * rate
            for i, a in enumerate(self.angles):
                t = (self.phase + i / 3) % 1
                # Match position and velocity across both ends of the swing.
                swing = max(0.0, 3 * t - 2)
                sweep = swing - math.sin(math.tau * swing) / math.tau
                stride = (1 / 3 - t + sweep) / frequency
                dz = 0.12 * math.sin(math.pi * swing) ** 2 * self.lift
                dr = stride * (vx * math.cos(a) + vy * math.sin(a))
                tangent = stride * (
                    -vx * math.sin(a) + vy * math.cos(a) + 2.06 * self.turn
                )
                yaw, pitch, knee = foot_angles(1.6 + dr, tangent, -1 + dz)
                d.ctrl[3 * i : 3 * i + 3] = yaw, pitch, knee
            blend = min(1.0, d.time / 0.16)
            blend = blend * blend * (3 - 2 * blend)
            d.ctrl[:] = self.start * (1 - blend) + blend * d.ctrl
            mujoco.mj_step(m, d)
        q = np.zeros(19)
        q[self.keep] = d.qpos
        return q
