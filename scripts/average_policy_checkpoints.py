"""Weight-average two compatible Leaper policy checkpoints (model soup).

Averaging nearby fine-tunes keeps one checkpoint file while trading off
per-gait strengths (e.g. reverse tracking vs. trot contact slip).  Network
floating-point tensors and observation running statistics are interpolated;
``log_std`` and optimizer state are taken from the first checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def soup(first: dict, second: dict, alpha: float) -> dict:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    out = {k: (v.copy() if torch.is_tensor(v) else v) for k, v in first.items()}
    out["network"] = dict(first["network"])
    with torch.no_grad():
        for key, value in first["network"].items():
            other = second["network"][key]
            if key == "log_std" or not torch.is_tensor(value):
                continue
            if value.is_floating_point():
                out["network"][key] = alpha * value.float() + (1.0 - alpha) * other.float()
        if "obs_scaler" in first and "obs_scaler" in second:
            scaler = dict(first["obs_scaler"])
            for key in ("running_mean", "running_variance"):
                scaler[key] = (
                    alpha * first["obs_scaler"][key].float()
                    + (1.0 - alpha) * second["obs_scaler"][key].float()
                )
            scaler["current_count"] = torch.maximum(
                first["obs_scaler"]["current_count"], second["obs_scaler"]["current_count"]
            )
            out["obs_scaler"] = scaler
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    a = torch.load(args.first, map_location="cpu", weights_only=False)
    b = torch.load(args.second, map_location="cpu", weights_only=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup(a, b, args.alpha), args.out)
    print(f"saved {args.out} alpha={args.alpha}")


if __name__ == "__main__":
    main()
