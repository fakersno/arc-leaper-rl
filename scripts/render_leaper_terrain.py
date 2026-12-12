"""Make a real-time, labelled terrain traversal montage from recorded physics."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_leaper import render_frame, renderer_setup


def main():
    p = argparse.ArgumentParser()
    p.add_argument("evaluations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--include-failures", action="store_true")
    a = p.parse_args()
    results = json.loads((a.evaluations / "summary.json").read_text())
    chosen = {}
    for result in results:
        if (result["passed"] or a.include_failures) and result["kind"] not in chosen:
            chosen[result["kind"]] = result
    a.output.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(a.output / "terrain-demo.mp4"),
        fps=30,
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )
    images = []
    count = 0
    try:
        for kind, result in chosen.items():
            replay = np.load(a.evaluations / f"{kind}_{result['seed']}" / "replay.npz")
            bundle = renderer_setup(result["model"])
            try:
                first = 90
                last = min(len(replay["qpos"]), first + 240)
                for i in range(first, last):
                    actual = replay["velocity"][i, 0]
                    verdict = "PASS" if result["passed"] else "FAIL - see evaluation"
                    caption = f"{kind.upper()} | target {result['target_speed']:.1f} m/s | actual {actual:+.2f} m/s | {verdict}"
                    frame = render_frame(bundle, replay["qpos"][i], caption, i / 30)
                    cv2.putText(
                        frame,
                        "Terrain-aware PPO | physical replay at 1x speed",
                        (20, 700),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (190, 210, 205),
                        1,
                        cv2.LINE_AA,
                    )
                    writer.append_data(frame)
                    count += 1
                    if i == first + 120:
                        images.append(Image.fromarray(frame).resize((480, 360)))
            finally:
                bundle[-1].close()
    finally:
        writer.close()
    sheet = Image.new("RGB", (1920, 360 * ((len(images) + 3) // 4)))
    for i, img in enumerate(images):
        sheet.paste(img, ((i % 4) * 480, (i // 4) * 360))
    sheet.save(a.output / "terrain-storyboard.jpg")
    cap = cv2.VideoCapture(str(a.output / "terrain-demo.mp4"))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    if decoded != count:
        raise RuntimeError("Incomplete terrain video")
    info = dict(
        video=str(a.output / "terrain-demo.mp4"),
        frames=count,
        decoded_frames=decoded,
        fps=30,
        seconds=count / 30,
        families=list(chosen),
        playback_speed=1.0,
    )
    (a.output / "video_validation.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
