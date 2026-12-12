"""Author a reference-reconstructed, articulated Leaper mesh and MuJoCo rig.

All geometry is generated here; no game meshes/textures are redistributed.
Run from the checkout root with .venv/Scripts/python scripts/build_leaper.py.
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh as tm

OUT = Path("data/leaper")
R = 0.46
UPPER = np.array([0.90, 0.0, 1.05])
LOWER = np.array([0.70, 0.0, -2.05])
ROOT_Z = 1.17
COLORS = {
    "armour": [79, 87, 80, 255],
    "edge": [46, 53, 49, 255],
    "steel": [111, 116, 111, 255],
    "dark": [26, 31, 29, 255],
    "rubber": [32, 34, 32, 255],
    "red": [255, 24, 9, 255],
    "lens": [51, 14, 10, 255],
    "brass": [135, 121, 74, 255],
}


def rotation_z(angle):
    return tm.transformations.rotation_matrix(angle, [0, 0, 1])


def transform(mesh, pos=(0, 0, 0), axis=None):
    if axis is not None:
        mesh.apply_transform(tm.geometry.align_vectors([0, 0, 1], axis))
    mesh.apply_translation(pos)
    return mesh


def cylinder(p, q, radius, sections=16):
    p, q = np.array(p), np.array(q)
    return transform(
        tm.creation.cylinder(radius, np.linalg.norm(q - p), sections=sections),
        (p + q) / 2,
        q - p,
    )


def sphere(pos, scale):
    m = tm.creation.icosphere(subdivisions=3)
    m.apply_scale(scale)
    return transform(m, pos)


def ring(center, axis, major, minor, sections=48):
    return transform(
        tm.creation.torus(
            major_radius=major,
            minor_radius=minor,
            major_sections=sections,
            minor_sections=8,
        ),
        center,
        axis,
    )


def plate(p, q, width0, width1, depth, offset=(0, 0, 0)):
    """Chamfered tapered armour plate along a link's local z axis."""
    p, q = np.array(p), np.array(q)
    length = np.linalg.norm(q - p)
    vertices = []
    outline = [
        (-0.72, -1),
        (0.72, -1),
        (1, -0.65),
        (1, 0.65),
        (0.72, 1),
        (-0.72, 1),
        (-1, 0.65),
        (-1, -0.65),
    ]
    for z, width in [(-length / 2, width0), (length / 2, width1)]:
        vertices += [[x * width / 2, y * depth / 2, z] for x, y in outline]
    m = tm.convex.convex_hull(np.array(vertices))
    m.apply_transform(tm.geometry.align_vectors([0, 0, 1], q - p))
    m.apply_translation((p + q) / 2 + np.array(offset))
    return m


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meshes").mkdir(exist_ok=True)
    root = ET.Element("mujoco", model="Leaper reference reconstruction")
    ET.SubElement(root, "compiler", angle="radian", meshdir="meshes", autolimits="true")
    ET.SubElement(
        root,
        "option",
        timestep="0.008333333333",
        integrator="implicitfast",
        gravity="0 0 -9.81",
    )
    ET.SubElement(root, "size", njmax="128", nconmax="32")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.32 0.32 0.32", diffuse="0.7 0.7 0.7")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".16 .20 .25",
        rgb2=".38 .41 .44",
        width="512",
        height="3072",
    )
    ET.SubElement(
        assets,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1=".13 .15 .16",
        rgb2=".18 .20 .21",
        width="512",
        height="512",
    )
    ET.SubElement(
        assets,
        "material",
        name="floor_mat",
        texture="grid",
        texrepeat="40 40",
        reflectance="0",
    )
    for name, rgba in COLORS.items():
        ET.SubElement(
            assets,
            "material",
            name=name,
            rgba=" ".join(str(v / 255) for v in rgba),
            shininess=".5" if name == "steel" else ".2",
            specular=".3",
            emission=".8" if name == "red" else "0",
        )
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "joint", damping="3", armature=".12", frictionloss=".4")
    ET.SubElement(
        defaults,
        "geom",
        contype="2",
        conaffinity="1",
        friction="1 .02 .002",
        solref=".015 1",
        solimp=".9 .95 .001",
    )
    ET.SubElement(defaults, "position", kp="6000", kv="160", forcerange="-2500 2500")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        name="key",
        pos="3 -4 8",
        dir="-.2 .3 -1",
        diffuse=".9 .87 .8",
        castshadow="true",
    )
    ET.SubElement(
        world, "light", name="fill", pos="-3 3 5", dir=".2 -.1 -1", diffuse=".4 .5 .65"
    )
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="200 200 .1",
        material="floor_mat",
        contype="1",
        conaffinity="2",
    )
    body = ET.SubElement(world, "body", name="core", pos=f"0 0 {ROOT_Z}")
    ET.SubElement(body, "freejoint", name="root")
    ET.SubElement(body, "inertial", pos="0 0 0", mass="80", diaginertia="12 12 12")
    ET.SubElement(
        body,
        "geom",
        name="core_collision",
        type="sphere",
        size=".55",
        rgba=".25 .28 .25 1",
        group="3",
    )
    actuator = ET.SubElement(root, "actuator")
    scene = tm.Scene()
    parts = {}
    transforms = {"core": tm.transformations.translation_matrix([0, 0, ROOT_Z])}
    parents = {"core": None}

    def add_mesh(b, name, m, material):
        parts.setdefault((b.get("name"), material), []).append(m)

    add_mesh(body, "core", sphere([0, 0, 0], [0.55, 0.55, 0.55]), "dark")
    # Gapped, curved armour tiles follow the orb rather than a flat cube shell.
    for row in range(5):
        a0 = 0.16 + row * 0.55
        a1 = a0 + 0.50
        for sector in range(12):
            b0 = sector * 2 * math.pi / 12 + 0.025
            b1 = b0 + 2 * math.pi / 12 - 0.05
            verts = []
            for a in np.linspace(a0, a1, 5):
                for b in np.linspace(b0, b1, 5):
                    verts.append(
                        [
                            0.565 * math.sin(a) * math.cos(b),
                            0.565 * math.sin(a) * math.sin(b),
                            0.565 * math.cos(a),
                        ]
                    )
            faces = []
            for i in range(4):
                for j in range(4):
                    k = i * 5 + j
                    faces += [[k, k + 1, k + 5], [k + 1, k + 6, k + 5]]
            m = tm.Trimesh(vertices=verts, faces=faces, process=False)
            add_mesh(body, "shell", m, "armour" if (row + sector) % 4 else "edge")
    # The forward eye lies along +X; nested bezels frame an emissive red ring.
    for x, rad, minor, mat in [
        (0.49, 0.26, 0.055, "edge"),
        (0.55, 0.23, 0.025, "steel"),
        (0.58, 0.188, 0.018, "red"),
        (0.59, 0.155, 0.018, "dark"),
    ]:
        add_mesh(body, "eye", ring([x, 0, -0.015], [1, 0, 0], rad, minor), mat)
    add_mesh(
        body, "lens", cylinder([0.54, 0, -0.015], [0.59, 0, -0.015], 0.164, 48), "lens"
    )
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        p = [0.57, 0.259 * math.cos(a), -0.015 + 0.259 * math.sin(a)]
        add_mesh(
            body,
            "eye_bolt",
            cylinder(p, np.array(p) + [0.025, 0, 0], 0.023, 8),
            "steel",
        )
    for h, rad in [(-0.4, 0.45), (-0.5, 0.36)]:
        add_mesh(body, "bumper", ring([0, 0, h], [0, 0, 1], rad, 0.055), "steel")
    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
        p = np.array([0.45 * math.cos(a), 0.45 * math.sin(a), -0.37])
        add_mesh(
            body,
            "bumper_lug",
            transform(tm.creation.box([0.13, 0.12, 0.13]), p),
            "edge",
        )

    for name, angle in [
        ("fl", math.pi / 4),
        ("fr", -math.pi / 4),
        ("rl", 3 * math.pi / 4),
        ("rr", -3 * math.pi / 4),
    ]:
        pos = [R * math.cos(angle), R * math.sin(angle), 0.10]
        hip = ET.SubElement(
            body,
            "body",
            name=f"{name}_hip",
            pos=" ".join(map(str, pos)),
            euler=f"0 0 {angle}",
        )
        ET.SubElement(
            hip, "inertial", pos="0 0 0", mass="2", diaginertia=".025 .025 .025"
        )
        ET.SubElement(hip, "joint", name=f"{name}_yaw", axis="0 0 1", range="-.75 .75")
        upper = ET.SubElement(hip, "body", name=f"{name}_upper")
        ET.SubElement(
            upper, "joint", name=f"{name}_pitch", axis="0 1 0", range="-.7 .7"
        )
        ET.SubElement(
            upper, "inertial", pos=".45 0 .525", mass="10", diaginertia="2.0 2.0 .2"
        )
        ET.SubElement(
            upper,
            "geom",
            name=f"{name}_upper_collision",
            type="capsule",
            fromto="0 0 0 .9 0 1.05",
            size=".115",
            group="3",
        )
        lower = ET.SubElement(upper, "body", name=f"{name}_lower", pos=".9 0 1.05")
        ET.SubElement(
            lower, "joint", name=f"{name}_knee", axis="0 1 0", range="-.85 .85"
        )
        ET.SubElement(
            lower, "inertial", pos=".35 0 -1.025", mass="8", diaginertia="3.0 3.0 .12"
        )
        ET.SubElement(
            lower,
            "geom",
            name=f"{name}_lower_collision",
            type="capsule",
            fromto="0 0 0 .7 0 -2.05",
            size=".105",
            group="3",
        )
        ET.SubElement(
            lower,
            "geom",
            name=f"{name}_foot",
            type="sphere",
            pos=".7 0 -2.05",
            size=".16",
            mass="0",
            rgba=".08 .09 .08 1",
            group="3",
        )
        ET.SubElement(
            lower,
            "site",
            name=f"{name}_sole",
            pos=".7 0 -2.21",
            size=".025",
            rgba="1 .5 0 1",
        )
        for joint, rg in [
            ("yaw", "-.75 .75"),
            ("pitch", "-.7 .7"),
            ("knee", "-.85 .85"),
        ]:
            ET.SubElement(
                actuator,
                "position",
                name=f"{name}_{joint}",
                joint=f"{name}_{joint}",
                ctrlrange=rg,
            )
        transforms[f"{name}_hip"] = tm.transformations.translation_matrix(
            pos
        ) @ rotation_z(angle)
        transforms[f"{name}_upper"] = np.eye(4)
        transforms[f"{name}_lower"] = tm.transformations.translation_matrix(UPPER)
        parents[f"{name}_hip"] = "core"
        parents[f"{name}_upper"] = f"{name}_hip"
        parents[f"{name}_lower"] = f"{name}_upper"
        add_mesh(
            hip, "collar", cylinder([-0.11, 0, -0.02], [0.13, 0, 0.16], 0.20), "edge"
        )
        for b, vec in [(upper, UPPER), (lower, LOWER)]:
            length = np.linalg.norm(vec)
            unit = vec / length
            add_mesh(b, "frame", cylinder(vec * 0.04, vec * 0.96, 0.105), "dark")
            # Main split armour: wide shoulder and tapered distal plate.
            for lo, hi, w0, w1 in [(0.10, 0.57, 0.37, 0.46), (0.60, 0.92, 0.43, 0.25)]:
                add_mesh(b, "shield", plate(vec * lo, vec * hi, w0, w1, 0.23), "armour")
                add_mesh(
                    b,
                    "lip",
                    plate(
                        vec * lo, vec * hi, w0 + 0.025, w1 + 0.025, 0.07, [0, -0.15, 0]
                    ),
                    "edge",
                )
            # Visible offset hydraulic cylinder, polished rod and corrugated sleeve.
            a = vec * 0.13 + np.array([0, -0.17, 0])
            z = vec * 0.77 + np.array([0, -0.17, 0])
            add_mesh(b, "piston", cylinder(a, z, 0.057), "steel")
            for t in np.linspace(0.15, 0.52, 17):
                add_mesh(
                    b,
                    "rib",
                    ring(vec * t + [0, -0.17, 0], unit, 0.066, 0.012, 16),
                    "rubber",
                )
            for t in [0.15, 0.54, 0.65, 0.88]:
                p = vec * t
                add_mesh(
                    b,
                    "bolt",
                    cylinder(p + [0, -0.14, 0], p + [0, -0.16, 0], 0.023, 8),
                    "steel",
                )
        add_mesh(
            upper,
            "knee",
            cylinder(UPPER + [0, -0.16, 0], UPPER + [0, 0.16, 0], 0.18, 24),
            "edge",
        )
        add_mesh(
            upper,
            "knee_cap",
            cylinder(UPPER + [0, -0.17, 0], UPPER + [0, -0.20, 0], 0.105, 16),
            "steel",
        )
        for dy in [-0.18, 0.18]:
            add_mesh(
                upper,
                "knee_fin",
                plate(UPPER * 0.90, UPPER * 1.12, 0.22, 0.16, 0.055, [0, dy, 0]),
                "armour",
            )
        add_mesh(
            lower,
            "ankle",
            cylinder(LOWER + [0, 0, 0.16], LOWER + [0, 0, -0.01], 0.12),
            "steel",
        )
        add_mesh(lower, "pad", sphere(LOWER, [0.163, 0.163, 0.16]), "rubber")
        for z in [0.06, 0.095, 0.13]:
            add_mesh(
                lower,
                "foot_cuff",
                ring(LOWER + [0, 0, z], [0, 0, 1], 0.13, 0.025, 24),
                "edge",
            )

    for name, parent in parents.items():
        scene.graph.update(
            frame_to=name, frame_from=parent or "world", matrix=transforms[name]
        )
    for i, ((b, material), meshes) in enumerate(parts.items()):
        mesh = tm.util.concatenate(meshes)
        mesh.visual.vertex_colors = COLORS[material]
        mesh_name = f"{b}_{material}"
        mesh.export(OUT / "meshes" / f"{mesh_name}.obj", include_color=False)
        ET.SubElement(assets, "mesh", name=mesh_name, file=f"{mesh_name}.obj")
        target = next(x for x in root.iter("body") if x.get("name") == b)
        ET.SubElement(
            target,
            "geom",
            name=f"visual_{mesh_name}",
            type="mesh",
            mesh=mesh_name,
            material=material,
            mass="0",
            contype="0",
            conaffinity="0",
            group="1",
        )
        scene.add_geometry(
            mesh, node_name=mesh_name, geom_name=mesh_name, parent_node_name=b
        )
    ET.indent(root)
    ET.ElementTree(root).write(OUT / "leaper.xml", encoding="unicode")

    def gltf_finish(tree):
        # glTF is Y-up; keep MuJoCo/body nodes Z-up below a conversion node.
        world_node = next(n for n in tree["nodes"] if n.get("name") == "world")
        world_node.pop("matrix", None)
        world_node["rotation"] = [-math.sqrt(0.5), 0, 0, math.sqrt(0.5)]
        tree["materials"] = []
        material_indices = {}
        for name in COLORS:
            material_indices[name] = len(tree["materials"])
            mat = dict(
                name=name,
                pbrMetallicRoughness=dict(
                    baseColorFactor=[1, 1, 1, 1],
                    metallicFactor=0.65
                    if name not in ("rubber", "red", "lens")
                    else 0.05,
                    roughnessFactor=0.55 if name != "rubber" else 0.85,
                ),
            )
            if name == "red":
                mat["emissiveFactor"] = [1, 0.03, 0.01]
            tree["materials"].append(mat)
        for mesh in tree["meshes"]:
            mat = mesh["name"].rsplit("_", 1)[-1]
            for primitive in mesh["primitives"]:
                primitive["material"] = material_indices[mat]
        tree.setdefault("extras", {})["source"] = (
            "Original reference reconstruction; not an extracted game asset"
        )

    scene.export(OUT / "leaper.glb", tree_postprocessor=gltf_finish)
    model = mujoco.MjModel.from_xml_path(str((OUT / "leaper.xml").resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    report = {
        "source": "Original procedural reconstruction using public reference images",
        "reference_url": "https://arcraiders.wiki/wiki/Leaper",
        "units": "metres, kilograms, radians",
        "estimated_dimensions": True,
        "nq": model.nq,
        "nv": model.nv,
        "actuators": model.nu,
        "mass_kg": float(model.body_mass.sum()),
        "visual_meshes": len(parts),
        "vertices": sum(len(m.vertices) for m in scene.geometry.values()),
        "root_height": ROOT_Z,
        "upper_vector": UPPER.tolist(),
        "lower_vector": LOWER.tolist(),
        "rig": "free core + four yaw/pitch/knee chains; joint zero is authored standing pose",
        "training_control": "procedural foot-trajectory IK + learned joint target residuals; no root assist",
    }
    (OUT / "model_info.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
