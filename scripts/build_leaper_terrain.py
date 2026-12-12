"""Generate seeded Leaper atlases and reproducible held-out courses."""

import argparse
from pathlib import Path

from instantmimic.envs.leaper.terrain import FAMILIES, atlas, course, write_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kind", choices=["atlas", *FAMILIES], default="atlas")
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or Path(f"data/leaper/terrain/{args.kind}_{args.seed}.xml")
    field = (
        atlas(args.seed)
        if args.kind == "atlas"
        else course(args.kind, args.seed, args.difficulty)
    )
    print(write_model(field, path))


if __name__ == "__main__":
    main()
