"""Create a synchronized comparison and validate every decoded video frame."""

import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def compare(old_path, new_path, output):
    captures = [cv2.VideoCapture(str(p)) for p in (old_path, new_path)]
    assert all(c.isOpened() for c in captures)
    fps = captures[0].get(cv2.CAP_PROP_FPS)
    assert abs(fps - 30.0) < 0.01
    expected = int(captures[0].get(cv2.CAP_PROP_FRAME_COUNT))
    assert expected == int(captures[1].get(cv2.CAP_PROP_FRAME_COUNT))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output), fps=fps, codec="libx264", quality=8, macro_block_size=1
    )
    previews, count = [], 0
    preview_ids = {0, 90, 360, 435, 600, 780, 1260, expected - 1}
    try:
        for index in range(expected):
            frames = []
            for cap, label in zip(
                captures,
                ("BEFORE: natural gait", "AFTER: transition training"),
                strict=True,
            ):
                ok, frame = cap.read()
                assert ok and np.std(frame) > 5.0, (label, index)
                frame = cv2.resize(frame, (640, 480))
                frame = cv2.copyMakeBorder(
                    frame, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25)
                )
                cv2.putText(
                    frame,
                    label,
                    (12, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )
                frames.append(frame)
            joined = np.hstack(frames)
            if index in preview_ids:
                previews.append(cv2.resize(joined, (960, 381)))
            writer.append_data(cv2.cvtColor(joined, cv2.COLOR_BGR2RGB))
            count += 1
        assert all(not c.read()[0] for c in captures)
    finally:
        for cap in captures:
            cap.release()
        writer.close()
    cv2.imwrite(str(output.with_suffix(".jpg")), np.vstack(previews))
    cap = cv2.VideoCapture(str(output))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert decoded == expected == count
    print(
        f"Validated {count} frames in each input and comparison; {count / fps:.2f}s at {fps:g}fps"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.old, args.new, args.output)
