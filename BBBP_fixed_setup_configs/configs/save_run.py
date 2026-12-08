"""Save an optional execution record immediately after running a notebook."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4


def save_run(config_path, *, workdir=".", files_used=None):
    """Use the checkout and runtime that were actually used. files_used overrides input paths."""
    path = Path(config_path).resolve()
    config = json.loads(path.read_text())
    root = path.parent.parent.parent
    setup = json.loads((root / config["fixed_setup"]).read_text())
    notebook = root / config["notebook"]
    workdir = Path(workdir).resolve()
    files_used = files_used or {}
    input_hashes = {}
    inputs = list(config["input_files"])
    optional_file = config["settings"].get("optional_baseline_accuracy_check")
    if optional_file and (optional_file in files_used or (workdir / optional_file).is_file()):
        inputs.append(optional_file)
    for name in inputs:
        if name.startswith("https://") and name not in files_used:
            input_hashes[name] = None  # The source notebook read the remote URL directly.
            continue
        source = Path(files_used[name]) if name in files_used else workdir / Path(name).name
        input_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None

    versions = {"python": platform.python_version()}
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "rdkit", "qiskit", "qiskit-aer"]:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    now = datetime.now(timezone.utc)
    record = {
        "recorded_utc": now.isoformat(),
        "checkout_commit_at_recording": git("rev-parse", "HEAD"),
        "notebook_git_status": git("status", "--porcelain", "--", config["notebook"]),
        "notebook_on_disk_sha256": hashlib.sha256(notebook.read_bytes()).hexdigest(),
        "config": config,
        "fixed_setup": setup,
        "actual_input_sha256": input_hashes,
        "runtime_versions": versions,
    }
    dest = workdir / "run_records"
    dest.mkdir(exist_ok=True)
    name = f"{now:%Y%m%dT%H%M%SZ}_{config['run']}_{uuid4().hex[:8]}.json"
    output = dest / name
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    return output
