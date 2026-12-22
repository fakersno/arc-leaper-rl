"""Train the three flat-ground AMP stages in order with explicit handoffs."""

import subprocess
import sys
from pathlib import Path
from shutil import copytree

ROOT = Path(__file__).resolve().parents[1]


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)


def main():
    run(
        "scripts.build_leaper_amp", "--grounded", "--out", "logs/leaper_amp/grounded.pt"
    )
    for stage, iterations in [("grounded", 900), ("planted", 750), ("grip", 900)]:
        folder = ROOT / "logs/ppo/leaper" / f"amp_{stage}"
        previous = set(folder.glob("*"))
        run("instantmimic.train", "--config-name", f"leaper/amp_{stage}")
        new = [p for p in folder.glob("*") if p not in previous and p.is_dir()]
        if len(new) != 1:
            raise RuntimeError(f"Expected one new training run under {folder}")
        run_dir = new[0]
        checkpoint = run_dir / "checkpoints" / f"agent_iter_{iterations}.pt"
        if not checkpoint.exists():
            raise RuntimeError(f"Training ended before {checkpoint}")
        if stage != "grip":
            cache = ROOT / "logs/leaper_amp" / stage
            copytree(run_dir / "run_bundle", cache / "run_bundle", dirs_exist_ok=True)
            (cache / "checkpoints").mkdir(exist_ok=True)
            from shutil import copy2

            copy2(checkpoint, cache / "checkpoints")
        print("Completed", checkpoint, flush=True)


if __name__ == "__main__":
    main()
