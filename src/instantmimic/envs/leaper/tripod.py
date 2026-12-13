"""Three-leg recovery for the live viewer. SI units, body +X forward."""

from pathlib import Path
import xml.etree.ElementTree as ET
import math
import mujoco
import numpy as np

LEGS = ("fl", "fr", "rl", "rr")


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
        self.data.qpos[:] = q[self.keep]
        self.data.qvel[:] = v[np.r_[:6, np.array(self.indices) + 6]]
        self.start = self.data.qpos[7:].copy()
        self.angles = [
            math.atan2(*self.model.body(k + "_hip").pos[1::-1])
            for k in LEGS
            if k != missing
        ]
        self.phase = 0.0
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
            torque[2] = 2800 * (turn - (rot @ d.qvel[3:6])[2])
            d.xfrc_applied[1, 3:] = np.clip(torque, -3800, 3800) if assist else 0
            rate = min(1.0, abs(forward) + 3 * abs(turn))
            self.phase += dt * 1.65 * rate
            for i, a in enumerate(self.angles):
                t = (self.phase + i / 3) % 1
                # Two feet in stance, one in swing. Invert the neutral foot Jacobian.
                swing = max(0.0, (t - 2 / 3) * 3)
                stride = (0.5 - 1.5 * t + 3 * swing) / 1.65 * (2 / 3) / max(rate, 0.6)
                dz = 0.14 * math.sin(math.pi * swing) * rate
                dr = stride * forward * math.cos(a)
                yaw = stride * (-forward * math.sin(a) + 2.06 * turn) / 1.6
                knee = (dz - 1.6 * dr) / 2.58
                pitch = -dr - 2.05 * knee
                d.ctrl[3 * i : 3 * i + 3] = yaw, pitch, knee
            blend = min(1.0, d.time / 0.16)
            d.ctrl[:] = self.start * (1 - blend) + blend * d.ctrl
            mujoco.mj_step(m, d)
        q = np.zeros(19)
        q[self.keep] = d.qpos
        return q
