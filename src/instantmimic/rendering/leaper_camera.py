"""Mouse orbit and world-space panning for the live Leaper viewer."""

import math

import cv2
import numpy as np


class OrbitCamera:
    # Azimuth is the viewing direction relative to the robot's forward axis.
    views = (
        ("Follow", 155, -15),
        ("Rear", 0, -18),
        ("Side", 90, -10),
        ("Front", 180, -12),
        ("Top", 0, -89),
    )

    def __init__(self):
        self.distance = 6.6
        self.heading = 0.0
        self.center = np.zeros(3)
        self.select(0)

    def select(self, index):
        self.index = index % len(self.views)
        _, offset, self.pitch = self.views[self.index]
        self.azimuth = self.heading + offset
        self.follow = True
        self.detached = False
        self.drag = None

    def key(self, key):
        if key == 9:
            self.select(self.index + 1)
        elif key in (ord("f"), ord("F")):
            self.select(self.index)
        elif key in (ord("h"), ord("H")):
            self.distance = 6.6
            self.select(0)

    def mouse(self, event, x, y, flags, _param=None):
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xFFFF
            if delta >= 32768:
                delta -= 65536
            factor = math.exp(-0.14 * delta / 120)
            self.distance = min(40.0, max(1.5, self.distance * factor))
        elif event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.drag = (x, y, event == cv2.EVENT_RBUTTONDOWN)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            px, py, pan = self.drag
            if not flags & (cv2.EVENT_FLAG_RBUTTON if pan else cv2.EVENT_FLAG_LBUTTON):
                self.drag = None
                return
            self.drag = (x, y, pan)
            dx, dy = x - px, y - py
            self.follow = False
            if pan:
                self.detached = True
                a, b = map(math.radians, (self.azimuth, self.pitch))
                right = np.array([math.sin(a), -math.cos(a), 0])
                up = np.array(
                    [
                        -math.cos(a) * math.sin(b),
                        -math.sin(a) * math.sin(b),
                        math.cos(b),
                    ]
                )
                self.center += (dy * up - dx * right) * self.distance / 840
            else:
                self.azimuth -= dx * 0.35
                self.pitch = min(15, max(-89, self.pitch - dy * 0.3))

    def apply(self, camera, yaw):
        self.heading = math.degrees(yaw)
        if self.follow:
            self.azimuth = self.heading + self.views[self.index][1]
        if not self.detached:
            self.center[:] = camera.lookat
        camera.lookat[:] = self.center
        camera.azimuth = self.azimuth
        camera.elevation = self.pitch
        camera.distance = self.distance

    def label(self):
        mode = (
            self.views[self.index][0]
            if self.follow
            else ("Free" if self.detached else "Orbit")
        )
        return f"{mode} {self.distance:.1f}m  |  Tab view  F follow  H reset  |  Drag orbit / RMB pan / Wheel zoom"
