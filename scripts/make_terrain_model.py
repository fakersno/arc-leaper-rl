"""Generate training terrain models for the humanoid.

The floor stays a plane at z=0 and the terrain is a grid of box tiles whose
heights come from scripts/terrain.py. Tiles carry the floor's contact flags
(contype=2, conaffinity=1) so the feet and the body geoms collide with them the
same way they collide with the flat floor.

Examples
    python scripts/make_terrain_model.py --preset mixed
    python scripts/make_terrain_model.py --preset stairs_up --scale 1.5 --tile 0.3
    python scripts/make_terrain_model.py --preset noise --seed 42 --both
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from terrain import FEATURE_IDS, preset  # noqa: E402

MJCF_DIR = Path("data/humanoid/mjcf")
META_DIR = Path("data/local")


def write_model(source, target, terrain):
    half = terrain.tile / 2.0
    lines = []
    for i in range(terrain.nx):
        for j in range(terrain.ny):
            h = float(terrain.heights[i, j])
            if h < 1e-4:
                continue
            x, y = terrain.tile_centre(i, j)
            lines.append(
                '    <geom name="tile_%d_%d" type="box" pos="%.4f %.4f %.4f" '
                'size="%.4f %.4f %.4f" contype="2" conaffinity="1" '
                'friction="1.0 0.05 0.05"/>'
                % (i, j, x, y, h / 2.0, half, half, h / 2.0)
            )
    block = "  <worldbody>\n" + "\n".join(lines) + "\n  </worldbody>\n"
    text = (MJCF_DIR / source).read_text(encoding="utf-8")
    if "</mujoco>" not in text:
        raise SystemExit(f"{source}: no </mujoco> marker")
    (MJCF_DIR / target).write_text(
        text.replace("</mujoco>", block + "</mujoco>"), encoding="utf-8"
    )
    return len(lines)


def write_metadata(target, terrain, args, tiles):
    inverse = {v: k for k, v in FEATURE_IDS.items()}
    regions = []
    for feature in terrain.features:
        mask = terrain.labels == FEATURE_IDS[feature.kind]
        if not mask.any():
            continue
        rows = np.where(mask.any(axis=1))[0]
        x0 = terrain.origin_x + (rows.min() - terrain.nx // 2) * terrain.tile
        x1 = terrain.origin_x + (rows.max() + 1 - terrain.nx // 2) * terrain.tile
        regions.append(
            {
                "name": feature.label(),
                "kind": feature.kind,
                "x_start": round(float(x0), 3),
                "x_end": round(float(x1), 3),
                "height_min": round(float(terrain.heights[mask].min()), 4),
                "height_max": round(float(terrain.heights[mask].max()), 4),
            }
        )
    META_DIR.mkdir(parents=True, exist_ok=True)
    path = META_DIR / (Path(target).stem + ".json")
    # The height grid lets the environment start the avatar anywhere on the
    # course, lifted onto the terrain there.
    np.savez(
        META_DIR / (Path(target).stem + "_heights.npz"),
        heights=terrain.heights.astype(np.float32),
        tile=np.float32(terrain.tile),
        origin_x=np.float32(terrain.origin_x),
        origin_y=np.float32(terrain.origin_y),
    )
    path.write_text(
        json.dumps(
            {
                "model": target,
                "preset": args.preset,
                "tile": terrain.tile,
                "grid": [terrain.nx, terrain.ny],
                "area_m": [terrain.nx * terrain.tile, terrain.ny * terrain.tile],
                "tiles": tiles,
                "height_max": round(float(terrain.heights.max()), 4),
                "seed": args.seed,
                "scale": args.scale,
                "regions": regions,
                "feature_ids": inverse,
            },
            indent=2,
        )
    )
    return path


def preview(terrain, rows=18):
    """ASCII height map, x to the right (forward), y down (lateral)."""

    step_i = max(1, terrain.nx // 48)
    step_j = max(1, terrain.ny // rows)
    glyphs = " .:-=+*#%@"
    top = max(float(terrain.heights.max()), 1e-6)
    lines = []
    for j in range(0, terrain.ny, step_j):
        line = ""
        for i in range(0, terrain.nx, step_i):
            value = float(terrain.heights[i, j]) / top
            line += glyphs[min(len(glyphs) - 1, int(value * (len(glyphs) - 1)))]
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preset",
        default="mixed",
        choices=[
            "mixed",
            "slope_up",
            "slope_down",
            "stairs_up",
            "stairs_down",
            "noise",
            "bumps",
        ],
    )
    parser.add_argument("--tile", type=float, default=0.4)
    parser.add_argument("--width", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--source", default="humanoid_pd_collide.xml")
    parser.add_argument("--target", default="humanoid_pd_collide_terrain.xml")
    parser.add_argument(
        "--both",
        action="store_true",
        help="Also write the hands variant used by the control environment.",
    )
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    terrain = preset(
        args.preset, tile=args.tile, width=args.width, seed=args.seed, scale=args.scale
    )
    tiles = write_model(args.source, args.target, terrain)
    meta = write_metadata(args.target, terrain, args, tiles)
    print(
        "%s | preset %s | grid %dx%d tiles of %.2f m | area %.1f x %.1f m | "
        "tiles %d | height max %.3f m"
        % (
            args.target,
            args.preset,
            terrain.nx,
            terrain.ny,
            terrain.tile,
            terrain.nx * terrain.tile,
            terrain.ny * terrain.tile,
            tiles,
            float(terrain.heights.max()),
        )
    )
    for row in terrain.summary():
        print("  ", row)
    print("   metadata", meta)

    if args.both:
        hands = args.target.replace("humanoid_pd_", "humanoid_pd_hands_")
        hands_tiles = write_model(
            args.source.replace("humanoid_pd_", "humanoid_pd_hands_"), hands, terrain
        )
        write_metadata(hands, terrain, args, hands_tiles)
        print("   hands variant", hands, "tiles", hands_tiles)

    if args.preview:
        print("   height map (x -> right, y -> down):")
        for line in preview(terrain):
            print("   |" + line + "|")

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(MJCF_DIR / args.target))
    print("   loaded model ngeom", model.ngeom)


if __name__ == "__main__":
    main()
