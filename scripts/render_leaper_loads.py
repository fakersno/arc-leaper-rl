"""Compare two flat policies with a synchronized 1.5 s per-foot load trace."""

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from scripts.launch import JOINT_NATIVE_DR
from scripts.render_model_showcase import (
    configure_process,
    prepare_environment_runtime,
    record,
    render_frame,
    renderer_setup,
)

SEQUENCE = [
    (1.5, 0.0, 0.0),
    (3.0, 2.2, 0.0),
    (1.5, 2.2, 0.6),
    (3.0, 5.4, 0.0),
    (1.0, 0.0, 0.0),
    (2.0, -1.8, 0.0),
]


def panel(bundle, rec, index):
    row = rec["frames"][index]
    img = render_frame(
        bundle,
        row["q"],
        f"command {row['forward']:+.1f} m/s   yaw {row['yaw']:+.2f} rad/s    actual {row['vx']:+.2f} m/s",
        row["t"],
        title=rec["label"],
        camera_z=row["q"][2] + 0.62,
    )
    frame = np.full((674, 720, 3), (15, 22, 25), dtype=np.uint8)
    frame[:540] = cv2.resize(img, (720, 540), interpolation=cv2.INTER_AREA)
    cv2.putText(
        frame,
        "FOOT LOAD   /   >50 N                       LAST 1.5 s   >",
        (20, 565),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (183, 199, 198),
        1,
        cv2.LINE_AA,
    )
    trace = np.vstack(
        [r["loads"] for r in rec["frames"][max(0, index - 44) : index + 1]]
    )
    for leg, name in enumerate(("Front L", "Front R", "Rear L", "Rear R")):
        y = 580 + leg * 22
        col = (77, 222, 186) if leg < 2 else (246, 179, 83)
        cv2.putText(
            frame,
            name,
            (20, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (229, 235, 234),
            1,
            cv2.LINE_AA,
        )
        frame[y : y + 12, 130:670] = (40, 54, 58)
        bar = np.where((trace[:, leg] > 50)[:, None], col, (40, 54, 58)).repeat(
            3, axis=0
        )
        frame[y : y + 12, 670 - len(bar) : 670] = bar
        cv2.circle(
            frame,
            (692, y + 6),
            7,
            col if trace[-4:, leg].max() > 50 else (40, 54, 58),
            -1,
        )
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--charge", action="store_true")
    a = parser.parse_args()
    sequence = (
        [
            (0.7, 0.0, 0.0),
            (2.6, 5.4, 0.0),
            (1.9, 4.35, 0.72),
            (1.9, 4.35, -0.72),
            (2.5, 5.4, 0.0),
            (1.4, 2.2, 0.9),
            (1.0, 0.0, 0.0),
        ]
        if a.charge
        else SEQUENCE
    )
    configure_process()
    prepare_environment_runtime()
    recs = [
        record(
            path,
            label,
            12,
            foot_loads=True,
            sequence=sequence,
            menu9=a.charge and path == JOINT_NATIVE_DR,
        )
        for path, label in [
            (JOINT_NATIVE_DR, "09    DR v3"),
            (
                a.checkpoint,
                "10    AMP   /   CHARGE" if a.charge else "02    AMP   /   PLANTED",
            ),
        ]
    ]
    bundle = renderer_setup("data/leaper/terrain/live_flat.xml")
    bundle[2].distance = 8.8
    bundle[2].elevation = -17
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(
            str(a.out / "compare.mp4"),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        ) as writer:
            for i in range(360):
                pair = np.hstack([panel(bundle, r, i) for r in recs])
                writer.append_data(pair)
                if i in (38, 126, 251):
                    cv2.imwrite(
                        str(a.out / f"sample-{i}.jpg"),
                        cv2.cvtColor(pair, cv2.COLOR_RGB2BGR),
                    )
    finally:
        bundle[-1].close()


if __name__ == "__main__":
    main()
