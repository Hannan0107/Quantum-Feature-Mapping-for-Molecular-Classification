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
    modes.add_argument("--script", type=int, choices=range(1, 15), metavar="01–14",
                       help="Run only the numbered script, for example --script 09.")
    modes.add_argument("--list", action="store_true", help="List the available scripts and exit.")
    parser.add_argument("--splits", choices=["10", "100", "both"],
                        help="Split set for script 02 or 03 (default: both).")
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
    scripts = {int(path.name[:2]): path for path in sorted(
        Path(__file__).resolve().parent.glob("[0-9][0-9]_*.py")
    )}
    if args.splits and args.script not in (2, 3):
        parser.error("--splits can be used with --script 02 or --script 03")
    if args.list:
        for path in scripts.values():
            print(path.name)
        return
    config = args.config.resolve()
    profile = load(config)
    if args.script is not None:
        script = scripts[args.script]
        command = [sys.executable, "-u", str(script), "--config", str(config)]
        if args.splits:
            command.extend(["--splits", args.splits])
        print(f"Running {script.name}", flush=True)
        raise SystemExit(subprocess.run(command).returncode)
    if args.check:
        print("Installed packages:", package_versions())
        for kind in ("10", "100"):
            exp = Experiment(profile, 2, kind)
            print(f"{exp.n} molecules, {len(exp.splits)} splits. Saved {exp.split_file}")
        print("Dataset and split checks passed.")
        return

    steps = [2, 5, 8, 9, 10, 12, 14] if args.comparison_only else range(1, 15)
    for number in steps:
        script = scripts[number]
        print(f"\nRunning {script.name}", flush=True)
        subprocess.run([sys.executable, "-u", str(script), "--config", str(config)], check=True)
    print(f"\nFinal comparison saved under {profile['output_dir']}")


if __name__ == "__main__":
    main()
