"""Three-legged residual policy over terrain-aware foot targets, 30 Hz / 120 Hz."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .tripod import Tripod, foot_angles

WEIGHTS = Path("data/leaper/policies/tripod/ars.npy")
SHAPE = (9, 13)
WALK, RUN = 1.05, 2.1


def clip(x, bound):
    return max(-bound, min(bound, x))


def crest_parameters():
    history = WEIGHTS.with_name("crests.jsonl").read_text(encoding="utf-8").splitlines()
    values = tuple(json.loads(history[-1])["params"])
    if len(values) != 7 or not np.isfinite(values).all():
        raise ValueError("Expected seven finite crest parameters")
    return values


class LearnedTripod(Tripod):
    """One shared policy with explicit front/rear and left/right damage inputs.

    Training supplies candidate matrices directly. The live controller loads
    the selected weights and the subsequent terrain calibration together.
    """

    obstacle = (0.0,) * 7

    def __init__(self, path, missing, q, v, weights=None):
        super().__init__(path, missing, q, v)
        if weights is None:
            self.obstacle = crest_parameters()
        self.weights = (
            np.load(WEIGHTS, allow_pickle=False) if weights is None else weights
        )
        if self.weights.shape != SHAPE or not np.isfinite(self.weights).all():
            raise ValueError("Invalid tripod policy")
        m = self.model
        self.h = (
            m.hfield_data.reshape(m.hfield_nrow[0], m.hfield_ncol[0])
            * m.hfield_size[0, 2]
        )
        self.hx, self.hy = m.hfield_size[0, :2]
        self.scale = (self.h.shape[1] - 1) / (2 * self.hx)
        self.axes = [(math.cos(a), math.sin(a)) for a in self.angles]
        self.front = 1 if missing[0] == "f" else -1
        self.left = 1 if missing[1] == "l" else -1

    def reset(self, q, v):
        super().reset(q, v)
        self.residual = np.zeros(SHAPE[0])
        self.last_z = np.zeros(3)
        self.tilt = np.zeros(2)
        self.body_z = None
        self.crest = 0.0
        self.stall = 0.0
        self.integral = 0.0

    def ground(self, x, y):
        h = self.h
        u = min(max((x + self.hx) * self.scale, 0), h.shape[1] - 1.00001)
        v = min(max((y + self.hy) * self.scale, 0), h.shape[0] - 1.00001)
        i, j = int(u), int(v)
        a, b = u - i, v - j
        return float(
            h[j, i] * (1 - max(a, b))
            + h[j + 1, i + 1] * min(a, b)
            + h[j, i + 1] * max(0, a - b)
            + h[j + 1, i] * max(0, b - a)
        )

    def step(self, forward, turn, assist=True, *, flight_bias=None):
        m, d = self.model, self.data
        dt = m.opt.timestep
        x, y = d.qpos[:2]
        rot = d.xmat[1].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy, vz = d.qvel[:3]
        u, w = c * vx + s * vy, c * vy - s * vx
        self.speed += clip(forward - self.speed, 0.115)
        self.turn += clip(turn - self.turn, 0.065)
        speed = self.speed
        run = min(1.0, max(0.0, (abs(speed) - 1.05) / 1.05))
        rate = min(1.0, abs(speed) + 3 * abs(self.turn))
        self.lift += clip(rate - self.lift, 0.17)

        def height(a, b):
            return self.ground(x + a * c - b * s, y + a * s + b * c)

        fl, fr, rl, rr = [height(a, b) for a in (1.45, -1.45) for b in (1.45, -1.45)]
        mean = (fl + fr + rl + rr) * 0.25
        gx = clip((fl + fr - rl - rr) / 5.8, 0.62)
        gy = clip((fl + rl - fr - rr) / 5.8, 0.55)
        rough = min(
            1.0,
            abs(fl + rr - fr - rl) + abs(height(0, 0) - mean) * 2 + abs(gx) + abs(gy),
        )
        err = clip(speed - u, 1.0)
        side = clip(w, 1.0)
        obs = np.array(
            [
                1.0,
                run,
                rate,
                err,
                side,
                clip(self.turn * 2.0, 1.0),
                clip(self.turn - d.qvel[5], 1.0),
                gx * 1.7,
                gy * 1.7,
                rough,
                clip(vz, 1.0),
                self.front,
                self.left,
            ]
        )
        self.residual += 0.32 * (np.tanh(self.weights @ obs) - self.residual)
        stride, lat, yaw_bias, cadence, lift, lean, pitch, balance, heave = (
            self.residual
        )
        # Upper body tracks a low-pass local support plane, without translational forces.
        self.tilt += 0.14 * (
            np.array([0.8 * gx + 0.1 * pitch, 0.8 * gy + 0.1 * lean]) - self.tilt
        )
        tx, ty = self.tilt
        up = np.array([-c * tx + s * ty, -s * tx - c * ty, 1.0]) / math.sqrt(
            1 + tx * tx + ty * ty
        )
        frequency = 1.47 + 0.41 * run + 0.20 * cadence
        duty = 0.69 - 0.115 * run
        self.integral = (
            clip(self.integral + 0.052 * (speed - u), 0.94) if abs(speed) > 0.1 else 0.0
        )
        fx = (
            speed * (1.17 + 0.24 * stride)
            + clip(0.65 * err, 0.58) * rate
            + self.integral
            + gx * rate
        )
        # Persistent speed error triggers a longer swing and wider support.
        self.stall += 0.1 * (min(1, max(0, self.integral * 2.0 - 0.7)) - self.stall)
        fx = clip(fx, 3.5)
        frequency *= 1.0 + (0.65 * abs(gx) - 0.22) * self.stall
        duty -= 0.11 * self.stall
        fy = clip(-0.85 * side + 0.42 * lat + gy * 1.4, 1.15) * rate
        omega = self.turn * 1.2 + 0.19 * yaw_bias * rate
        clearance = (
            0.16 + 0.07 * run + 0.15 * rough + 0.08 * lift + 0.11 * self.stall
        ) * self.lift
        crest = max(height(0, 0), height(0.32, 0), height(0.6, 0), height(-0.32, 0))
        envelope = max(crest, height(1.0, 0), height(-0.8, 0), height(1.4, 0))
        # Look for a narrow crest standing above both approaches.
        relief = max(
            height(a, 0) - max(height(a - 0.75, 0), height(a + 0.75, 0))
            for a in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
        )
        self.crest += 0.16 * (min(1.0, max(0.0, (relief - 0.18) * 5)) - self.crest)
        # Corrections for cadence, duty, lift, width, body height, stride and preview.
        df, dd, dl, dw, dh, ds, dp = self.obstacle
        frequency *= 1 + df * self.crest
        duty += dd * self.crest
        clearance += dl * self.crest * self.lift
        fx *= 1 + ds * self.crest
        ref = max(mean + 0.09, envelope - 0.08) + dh * self.crest
        if self.body_z is None:
            self.body_z = ref
        self.body_z += clip(0.18 * (ref - self.body_z), 0.065)
        widen = 0.14 * self.stall + dw * self.crest
        # Adapt stance height to each foot. Preview the next landing during swing.
        for i, (ca, sa) in enumerate(self.axes):
            a, b = (1.55 + widen) * ca + 0.29 * sa, 2.06 * sa
            t = (self.phase + i / 3) % 1.0
            swing = max(0.0, (t - duty) / (1.0 - duty))
            sweep = swing - math.sin(math.tau * swing) / math.tau
            travel = (duty * 0.5 - t + sweep) / frequency
            dx, dy = fx - b * omega, fy + a * omega
            px, py = a + travel * dx, b + travel * dy
            # Rotate the nominal foot into world space before sampling terrain.
            wx = x + rot[0, 0] * px + rot[0, 1] * py - rot[0, 2] * 0.9
            wy = y + rot[1, 0] * px + rot[1, 1] * py - rot[1, 2] * 0.9
            surface = max(
                self.ground(wx, wy), self.ground(wx + 0.17 * c, wy + 0.17 * s) - 0.05
            )
            if self.crest > 0.01:
                surface += self.crest * max(
                    0.0, self.ground(wx + dp * c, wy + dp * s) - surface
                )
            if swing > 0:
                reach = duty * 0.5 / frequency - travel
                landing = self.ground(
                    wx + (c * dx - s * dy) * reach, wy + (s * dx + c * dy) * reach
                )
                surface = max(surface, landing)
            plane = (tx * px + ty * py) * up[2]
            target = clip(
                surface
                - self.body_z
                - plane
                + 0.07 * heave
                + 0.06 * clip(vz, 1)
                - 0.06 * self.stall,
                0.68,
            )
            self.last_z[i] += clip(
                target - self.last_z[i], 0.09 if swing > 0 else 0.035
            )
        for _ in range(round(1 / (30 * dt))):
            rot = d.xmat[1].reshape(3, 3)
            angular = rot @ d.qvel[3:6]
            torque = (17000 + 4500 * balance) * np.cross(rot[:, 2], up) - 1800 * angular
            torque[2] = 4700 * (self.turn - angular[2]) + 600 * yaw_bias * rate
            d.xfrc_applied[1, 3:] = np.clip(torque, -3800.0, 3800.0) if assist else 0.0
            self.phase = (self.phase + frequency * dt) % 1.0
            for i, (ca, sa) in enumerate(self.axes):
                t = (self.phase + i / 3) % 1.0
                swing = max(0.0, (t - duty) / (1.0 - duty))
                sweep = swing - math.sin(math.tau * swing) / math.tau
                travel = (duty * 0.5 - t + sweep) / frequency
                offset = (widen - 0.51) * ca + 0.29 * sa
                dr = ca * offset + travel * (fx * ca + fy * sa)
                tangent = -sa * offset + travel * (-fx * sa + fy * ca + 2.06 * omega)
                dz = self.last_z[i] + clearance * math.sin(math.pi * swing) ** 2
                d.ctrl[3 * i : 3 * i + 3] = foot_angles(1.6 + dr, tangent, -1 + dz)
            if flight_bias is not None:
                d.ctrl[:] += flight_bias
                limits = m.actuator_ctrlrange
                np.clip(d.ctrl, limits[:, 0], limits[:, 1], out=d.ctrl)
            blend = min(1.0, d.time / 0.18)
            d.ctrl[:] = self.start + (d.ctrl - self.start) * (
                blend * blend * (3 - 2 * blend)
            )
            mujoco.mj_step(m, d)
        q = np.zeros(19)
        q[self.keep] = d.qpos
        return q
