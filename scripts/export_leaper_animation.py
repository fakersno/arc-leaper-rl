"""Attach actual simulated joint/root motion to the rigid GLB hierarchy."""

import argparse
import json
import struct
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def export(replay: Path, output: Path):
    source = Path("data/leaper/leaper.glb").read_bytes()
    size, kind = struct.unpack_from("<II", source, 12)
    assert kind == 0x4E4F534A
    doc = json.loads(source[20 : 20 + size])
    bsize, bkind = struct.unpack_from("<II", source, 20 + size)
    assert bkind == 0x004E4942
    binary = bytearray(source[28 + size : 28 + size + bsize])
    q = np.load(replay)["qpos"].astype(np.float32)
    # A 41-second take is useful for inspection; retain 30-Hz physical samples.
    times = np.arange(len(q), dtype=np.float32) / 30
    nodes = {n["name"]: i for i, n in enumerate(doc["nodes"])}
    samplers = []
    channels = []
    tracks = {}

    def accessor(values, kind):
        nonlocal binary
        while len(binary) % 4:
            binary.append(0)
        values = np.ascontiguousarray(values, dtype="<f4")
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(binary), byteLength=values.nbytes)
        )
        binary.extend(values.tobytes())
        acc = len(doc["accessors"])
        entry = dict(bufferView=view, componentType=5126, count=len(values), type=kind)
        if kind == "SCALAR":
            entry.update(min=[float(values.min())], max=[float(values.max())])
        doc["accessors"].append(entry)
        return acc

    time_accessor = accessor(times, "SCALAR")

    def channel(name, path, values):
        node = doc["nodes"][nodes[name]]
        if "matrix" in node:
            matrix = np.array(node.pop("matrix")).reshape(4, 4).T
            node["translation"] = matrix[:3, 3].tolist()
            node["rotation"] = Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()
        # Quaternion continuity prevents unintended full turns when interpolating.
        values = np.array(values, dtype=np.float32)
        if path == "rotation":
            for i in range(1, len(values)):
                if np.dot(values[i], values[i - 1]) < 0:
                    values[i] *= -1
        tracks[(nodes[name], path)] = values
        samplers.append(
            dict(
                input=time_accessor,
                output=accessor(values, "VEC4" if path == "rotation" else "VEC3"),
                interpolation="LINEAR",
            )
        )
        channels.append(
            dict(sampler=len(samplers) - 1, target=dict(node=nodes[name], path=path))
        )

    channel("core", "translation", q[:, :3])
    channel("core", "rotation", q[:, [4, 5, 6, 3]])
    for leg, (name, angle) in enumerate(
        [
            ("fl", np.pi / 4),
            ("fr", -np.pi / 4),
            ("rl", 3 * np.pi / 4),
            ("rr", -3 * np.pi / 4),
        ]
    ):
        yaw = q[:, 7 + 3 * leg] + angle
        channel(
            f"{name}_hip",
            "rotation",
            Rotation.from_rotvec(yaw[:, None] * [0, 0, 1]).as_quat(),
        )
        channel(
            f"{name}_upper",
            "rotation",
            Rotation.from_rotvec(q[:, 8 + 3 * leg, None] * [0, 1, 0]).as_quat(),
        )
        channel(
            f"{name}_lower",
            "rotation",
            Rotation.from_rotvec(q[:, 9 + 3 * leg, None] * [0, 1, 0]).as_quat(),
        )
    doc["animations"] = [
        dict(name="Learned physical locomotion", samplers=samplers, channels=channels)
    ]
    # Validate animated body frames against the actual simulator, not just GLB syntax.
    model = mujoco.MjModel.from_xml_path("data/leaper/leaper.xml")
    data = mujoco.MjData(model)
    parent = {
        child: i for i, n in enumerate(doc["nodes"]) for child in n.get("children", [])
    }
    conversion = Rotation.from_euler("x", -90, degrees=True).as_matrix()
    maximum_error = 0.0
    for frame in [0, len(q) // 2, len(q) - 1]:
        data.qpos[:] = q[frame]
        mujoco.mj_forward(model, data)
        cache = {}

        def world_matrix(index):
            if index in cache:
                return cache[index]
            node = doc["nodes"][index]
            if "matrix" in node:
                local = np.array(node["matrix"]).reshape(4, 4).T
            else:
                rotation = tracks.get((index, "rotation"))
                rotation = (
                    rotation[frame]
                    if rotation is not None
                    else node.get("rotation", [0, 0, 0, 1])
                )
                translation = tracks.get((index, "translation"))
                translation = (
                    translation[frame]
                    if translation is not None
                    else node.get("translation", [0, 0, 0])
                )
                local = np.eye(4)
                local[:3, :3] = Rotation.from_quat(rotation).as_matrix()
                local[:3, 3] = translation
            result = world_matrix(parent[index]) @ local if index in parent else local
            cache[index] = result
            return result

        for name, index in nodes.items():
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id <= 0:
                continue
            visual = world_matrix(index)
            position = conversion.T @ visual[:3, 3]
            rotation = conversion.T @ visual[:3, :3]
            error = max(
                np.abs(position - data.xpos[body_id]).max(),
                np.abs(rotation - data.xmat[body_id].reshape(3, 3)).max(),
            )
            maximum_error = max(maximum_error, float(error))
    if maximum_error > 2e-5:
        raise RuntimeError(f"Animated GLB does not match simulator: {maximum_error}")
    doc["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 4)
    binary += b"\0" * ((-len(binary)) % 4)
    total = 12 + 8 + len(header) + 8 + len(binary)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(header), 0x4E4F534A)
        + header
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    print(
        json.dumps(
            dict(
                output=str(output),
                frames=len(q),
                duration=float(times[-1]),
                channels=len(channels),
                validated_body_transform_max_error=maximum_error,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("replay", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.replay, a.output)
