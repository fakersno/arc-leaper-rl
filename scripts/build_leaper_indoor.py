"""Build a drive-through tunnel and industrial hall on the flat collision map."""

import xml.etree.ElementTree as ET
from pathlib import Path


def build():
    root = Path("data/leaper/terrain")
    tree = ET.parse(root / "live_flat.xml")
    world = tree.find("worldbody")

    def box(name, pos, size, color=".32 .38 .42", group=0, solid=True):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            rgba=color + " 1",
            group=str(group),
            contype="1" if solid else "0",
            conaffinity="2" if solid else "0",
        )

    gold = ".98 .55 .11"
    for side in (-1, 1):
        box(f"tunnel_{side}", (3, 3.4 * side, 6), (7, 0.2, 2))
        box(f"hall_{side}", (24, 6.25 * side, 7), (9, 0.25, 3), ".24 .32 .37")
        for x in (15, 33):
            box(f"portal_{side}_{x}", (x, 4.6 * side, 7), (0.25, 1.4, 3))
        for x in range(-4, 11, 2):
            box(
                f"marker_{side}_{x}",
                (x, 3.16 * side, 5.4),
                (0.11, 0.03, 1.4),
                gold,
                solid=False,
            )
        for x in (18, 24, 30):
            box(f"column_{side}_{x}", (x, 4.6 * side, 7), (0.4, 0.4, 3), ".58 .64 .65")
            box(
                f"band_{side}_{x}",
                (x, 4.6 * side, 5),
                (0.41, 0.41, 0.18),
                gold,
                solid=False,
            )
        box(
            f"lane_{side}",
            (13, 2.65 * side, 4.006),
            (26, 0.055, 0.005),
            gold,
            solid=False,
        )
    box("tunnel_roof", (3, 0, 8.15), (7, 3.6, 0.15), group=4)
    box("hall_roof", (24, 0, 10.15), (9.25, 6.5, 0.15), group=4)
    for x in (15, 33):
        box(f"lintel_{x}", (x, 0, 9), (0.25, 3.2, 1), ".8 .43 .1", 4)
    # A pallet stack blocks the direct line between the hall doors.
    box("pallet", (24, -1.1, 5.2), (1.1, 1.5, 1.2), ".68 .24 .09")
    for z in (4.25, 6.1):
        box(f"pallet_trim_{z}", (24, -1.1, z), (1.11, 1.51, .07), gold, solid=False)
    ET.indent(tree)
    tree.write(root / "live_navigator.xml", encoding="unicode")
    for node in tree.iter("joint"):
        if node.get("name","").endswith("_knee"):
            node.set("range","-1.6 1.0")
    for node in tree.iter("position"):
        if node.get("joint","").endswith("_knee"):
            node.set("ctrlrange","-1.6 1.0")
    tree.write(root / "live_feral.xml", encoding="unicode")


if __name__ == "__main__":
    build()
