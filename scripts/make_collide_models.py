"""Generate collision-enabled variants of the humanoid MJCF models.

The shipped models only collide through the two feet: every other body geom
uses the `geom_nocollide` class (contype=0, conaffinity=0), so a fallen avatar
sinks through the floor and no policy can learn to get up.

These variants enable floor-only collision (contype=1, conaffinity=2, which
matches the floor's contype=2/conaffinity=1 and leaves body-body and body-foot
pairs without contact) on the parts a fallen avatar actually rests on. The
arms, hands, clavicles and shins stay non-colliding: they are what catches the
floor during walking, turning and the tricks, and they are not needed to keep a
lying body above the ground.

The shapes are the model's own geoms, so the collision volume follows the
geometry exactly.

Usage: python scripts/make_collide_models.py
"""

from __future__ import annotations

from pathlib import Path

import mujoco

MJCF_DIR = Path("data/humanoid/mjcf")
SOURCES = ("humanoid_pd.xml", "humanoid_pd_hands.xml")
COLLIDE_GEOMS = (
    "pelvis",
    "upper_waist",
    "torso",
    "head",
    "right_thigh",
    "left_thigh",
)
OVERRIDE = 'contype="1" condim="3" conaffinity="2"'


def main() -> None:
    for name in SOURCES:
        source = MJCF_DIR / name
        text = source.read_text(encoding="utf-8")
        target = MJCF_DIR / name.replace(".xml", "_collide.xml")
        changed = 0
        for geom in COLLIDE_GEOMS:
            marker = f'<geom name="{geom}" class="geom_nocollide"'
            if marker not in text:
                raise SystemExit(f"{source}: geom {geom} not found")
            text = text.replace(marker, f'<geom name="{geom}" {OVERRIDE} class="geom_nocollide"')
            changed += 1
        target.write_text(text, encoding="utf-8")

        model = mujoco.MjModel.from_xml_path(str(target))
        colliding = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in range(model.ngeom)
            if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0
        ]
        print(
            "%s -> %s | patched %d geoms | colliding: %s"
            % (source.name, target.name, changed, ", ".join(sorted(colliding)))
        )


if __name__ == "__main__":
    main()
