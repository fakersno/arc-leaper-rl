"""Render the physical terrain atlas as a labelled, standalone catalogue."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from instantmimic.envs.leaper.terrain import FAMILIES, atlas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extreme", action="store_true")
    a = p.parse_args()
    if a.extreme:
        from instantmimic.envs.leaper.extreme_terrain import KINDS, make_course

        fig = plt.figure(figsize=(15, 12), facecolor="#e9eeeb")
        for i, kind in enumerate(KINDS):
            field = make_course(kind, large=False)
            ax = fig.add_subplot(3, 3, i + 1, projection="3d", facecolor="#e9eeeb")
            xy = np.linspace(-10, 10, 161)
            x, y = np.meshgrid(xy, xy)
            z = field.sample(x, y) - 4.0
            ax.plot_surface(
                x,
                y,
                z,
                cmap="terrain",
                linewidth=0,
                vmin=-1,
                vmax=2.5,
                rcount=161,
                ccount=161,
            )
            ax.view_init(28, -55)
            ax.set_title(kind.replace("_", " ").upper(), fontweight="bold")
            ax.set_zlim(-2, 3)
            ax.set_box_aspect((1, 1, 0.5))
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_zlabel("height (m)")
        fig.suptitle(
            "LEAPER / COMPLEX TERRAIN\n30deg ramps | 40cm stairs | 60cm blocks and pits",
            fontsize=17,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out = Path("workspaces/leaper/extreme/terrain_catalog.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130)
        print(out)
        return
    field = atlas(42)
    fig = plt.figure(figsize=(16, 8), facecolor="#e9eeeb")
    for i, kind in enumerate(FAMILIES):
        ax = fig.add_subplot(2, 4, i + 1, projection="3d", facecolor="#e9eeeb")
        center = field.centers[16 + i]
        xy = np.linspace(-10, 10, 65)
        x, y = np.meshgrid(xy, xy)
        z = field.sample(x + center[0], y + center[1]) - 1.6
        ax.plot_surface(
            x, y, z, cmap="terrain", linewidth=0, antialiased=True, vmin=-0.5, vmax=1.6
        )
        ax.view_init(28, -55)
        ax.set_title(kind.replace("_", " ").upper(), fontsize=12, fontweight="bold")
        ax.set_zlim(-0.6, 1.8)
        ax.set_box_aspect((1, 1, 0.45))
        ax.set_xlabel("x (m)", fontsize=8)
        ax.set_ylabel("y (m)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(
        "LEAPER / PROCEDURAL TERRAIN CATALOGUE\n8 families x 3 difficulty levels; held-out seeds for evaluation",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    output = Path("workspaces/leaper/terrain/terrain_catalog.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(output)


if __name__ == "__main__":
    main()
