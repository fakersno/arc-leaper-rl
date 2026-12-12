import argparse
import hashlib
import json
from pathlib import Path

import torch

from instantmimic.envs.leaper.extreme_terrain import (
    KINDS,
    emit,
    make_atlas,
    make_course,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", action="store_true")
    p.add_argument("--live-only", action="store_true")
    p.add_argument("--seed", type=int, default=317)
    p.add_argument("--difficulty", type=float, default=1.0)
    a = p.parse_args()
    out = Path("data/leaper/terrain")
    if a.live_only:
        if not 0.1 <= a.difficulty <= 1.0:
            p.error("difficulty must be between 0.1 and 1.0")
        from instantmimic.envs.leaper import extreme_terrain, terrain

        signature = dict(
            seed=a.seed,
            difficulty=a.difficulty,
            generator=hashlib.sha256(
                Path(extreme_terrain.__file__).read_bytes()
                + Path(terrain.__file__).read_bytes()
                + Path(__file__).read_bytes()
                + Path("data/leaper/leaper.xml").read_bytes()
            ).hexdigest(),
        )
        manifest = out / "live_manifest.json"
        if (
            manifest.exists()
            and json.loads(manifest.read_text()) == signature
            and all(
                (out / f"live_{kind}{suffix}").exists()
                for kind in KINDS
                for suffix in [".xml", ".bin", ".npz", ".json"]
            )
        ):
            print("Live maps cached")
            return
        for kind in KINDS:
            print(
                emit(
                    make_course(kind, seed=a.seed, difficulty=a.difficulty),
                    out / f"live_{kind}.xml",
                )
            )
        manifest.write_text(json.dumps(signature, indent=2))
        return
    print(emit(make_atlas(), out / "extreme_atlas.xml"))
    if a.maps:
        for kind in KINDS:
            print(emit(make_course(kind), out / f"live_{kind}.xml"))
    source = Path(
        "logs/ppo/leaper/terrain/2026-12-12_21-09-36_ppo_custom_terrain_curriculum_v1/checkpoints/agent_iter_2500.pt"
    )
    payload = torch.load(source, map_location="cpu", weights_only=False)
    payload["obs_scaler"]["current_count"].fill_(100000.0)
    torch.save(
        {"network": payload["network"], "obs_scaler": payload["obs_scaler"]},
        "data/local/leaper_extreme_init.pt",
    )
    Path("data/local/leaper_extreme_init.json").write_text(
        json.dumps(
            dict(
                source=str(source),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                operation="policy_init only; preserved weights/normalization, reset effective normalization count to adapt new command range",
            )
        )
    )


if __name__ == "__main__":
    main()
