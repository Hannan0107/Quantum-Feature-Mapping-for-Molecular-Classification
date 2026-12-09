"""Run the numbered analyses in dependency order from a dataset profile."""

import argparse
import subprocess
import sys
from pathlib import Path

from _experiment import DEFAULT, Experiment, load, package_versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT, help="Dataset profile JSON")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--comparison-only",
        action="store_true",
        help="Run the seven scripts needed for the final nine-model table.",
    )
    modes.add_argument(
        "--check",
        action="store_true",
        help="Validate dependencies, data and both split sets without fitting models.",
    )
    args = parser.parse_args()
    config = args.config.resolve()
    profile = load(config)
    if args.check:
        print("Installed packages:", package_versions())
        for kind in ("10", "100"):
            exp = Experiment(profile, 2, kind)
            print(f"{exp.n} molecules, {len(exp.splits)} splits. Saved {exp.split_file}")
        print("Dataset and split checks passed.")
        return

    steps = [2, 5, 8, 9, 10, 12, 14] if args.comparison_only else range(1, 15)
    for number in steps:
        (script,) = Path(__file__).resolve().parent.glob(f"{number:02d}_*.py")
        print(f"\nRunning {script.name}", flush=True)
        subprocess.run([sys.executable, "-u", str(script), "--config", str(config)], check=True)
    print(f"\nFinal comparison saved under {profile['output_dir']}")


if __name__ == "__main__":
    main()
