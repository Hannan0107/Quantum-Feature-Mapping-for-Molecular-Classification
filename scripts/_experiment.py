"""Shared configuration, dataset checks, split validation and run records."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "experiments" / "original.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def config_hash(obj):
    return digest(json.dumps(obj, sort_keys=True).encode())


def check_archive(path, expected):
    # A Windows checkout can add CRLFs without changing the rows.
    data = path.read_bytes()
    if expected not in (digest(data), digest(data.replace(b"\r\n", b"\n"))):
        raise ValueError(f"Archived file has changed: {path}. Use a custom profile for new data.")


def package_versions():
    return {
        p: version(p)
        for p in (
            "numpy",
            "pandas",
            "rdkit",
            "scikit-learn",
            "scipy",
            "qiskit",
            "qiskit-aer",
            "matplotlib",
            "seaborn",
        )
    }


def commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class Experiment:
    def __init__(self, profile, number, variant=None):
        self.profile = profile
        self.number = number
        self.name = profile["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name) or self.name == "raw_BBBP":
            raise ValueError("Choose a distinct dataset name using letters, digits, _ and -.")
        self.archive = profile["source"] == "archive"
        if profile["source"] not in {"archive", "custom"} or (
            not self.archive and self.name == "fixed_250"
        ):
            raise ValueError(
                "Choose archive or custom. Use a different dataset name for custom data."
            )
        self.out = (ROOT / profile["output_dir"]).resolve()
        if self.out in (ROOT, ROOT / "results", ROOT / "data", ROOT / "splits", ROOT / "scripts"):
            raise ValueError("Choose a dedicated results directory.")
        self.base = ROOT / profile["config_dir"]
        self.setup = load(self.base / "fixed_setup.json")
        self.circuit = self.setup["circuits"]["QMSE 10+2, RY and RXX"]
        if self.circuit["n_qubits"] != 12:
            raise ValueError("This 10 + 2 encoder requires 12 qubits.")
        suffix = f"*_{variant}_splits.json" if variant else "*.json"
        files = list((self.base / "runs").glob(f"{number:02d}_" + suffix))
        if len(files) != 1:
            raise ValueError(f"Expected one run config for {number:02d} in {self.base / 'runs'}")
        self.run = load(files[0])
        self.settings = self.run["settings"]
        self.seeds = self.run["random_seeds"]
        self.shots = self.run["shots_per_circuit"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.inputs = {}
        self.input_paths = {}
        self.archived_inputs = {}
        if number != 13:
            self.prepare_data()
        if self.run["split_set"]:
            self.prepare_splits(self.run["split_set"])
        if number in (1, 11) and (self.archive or number == 11):
            self.prepare_raw()
        for filename in self.run["input_files"]:
            if filename.startswith(("http", "data/", "splits/")) or filename == "BBBP.csv":
                continue
            self.resolve_result(Path(filename).name)
        if number == 12:
            self.resolve_result(self.settings["optional_baseline_accuracy_check"], optional=True)
        if "comparison" in self.settings:
            self.comparison = self.settings["comparison"]
            self.primary = self.comparison["primary_margin"]
            self.smaller, self.larger = self.comparison["sensitivity_margins"]
            if (
                not 0
                < self.smaller
                < self.primary
                < self.larger
                < -self.comparison["clearly_worse_below"]
            ):
                raise ValueError("Check comparison margins in the run settings.")

    def resolve_result(self, name, optional=False):
        """Use this dataset's local result first, then its configured fixed-study archive."""
        path = self.out / name
        manifest_path = self.profile.get("reference_manifest") if self.archive else None
        if not path.is_file() and manifest_path:
            manifest = load(ROOT / manifest_path)
            entry = manifest["files"].get(name)
            if entry is not None:
                folder = ROOT / manifest["directory"]
                candidate = folder / name
                same_setup = config_hash(self.setup) == manifest["fixed_setup"]
                same_settings = all(
                    config_hash(load(self.base / "runs" / template)) == manifest["templates"][template]
                    for template in entry["templates"]
                )
                if candidate.is_file() and same_setup and same_settings:
                    check_archive(candidate, entry["sha256"])
                    path = candidate
                    self.archived_inputs[name] = manifest["source_commit"]
                    print(f"Reading saved fixed-study input: {name}")
        if not path.is_file():
            if optional:
                return
            writers = []
            for template in sorted((self.base / "runs").glob("*.json")):
                outputs = load(template)["output_files"]
                if name in [Path(item).name for item in outputs]:
                    writers.append(template.name[:2])
            hint = " or ".join(writers)
            raise FileNotFoundError(
                f"Missing {name} in {self.out}. Run script {hint} with this dataset's config first."
            )
        self.input_paths[name] = path
        self.inputs[name] = digest(path.read_bytes())

    def prepare_data(self):
        import pandas as pd

        spec = self.setup["datasets"]["fixed_250"] if self.archive else self.profile
        source = ROOT / (spec["path"] if self.archive else spec["csv"])
        if self.archive:
            check_archive(source, spec["sha256"])
        frame = pd.read_csv(source)
        smiles, label = spec["smiles_column"], spec["label_column"]
        if smiles == label or not {smiles, label}.issubset(frame):
            raise ValueError(f"Check the column names in your profile for {source}")
        if not frame[smiles].map(lambda s: isinstance(s, str) and bool(s.strip())).all():
            raise ValueError("Missing or empty SMILES. Clean the CSV before generating splits.")
        if set(frame[label].unique()) != {0, 1}:
            raise ValueError("The label column must contain both 0 and 1 and no missing values.")
        self.df = pd.DataFrame({"smiles": frame[smiles], "p_np": frame[label].astype(int)})
        self.n = len(self.df)
        if not self.archive:
            from rdkit import Chem

            for i, text in enumerate(self.df.smiles):
                mol = Chem.MolFromSmiles(text)
                if mol is None or not mol.GetNumAtoms():
                    raise ValueError(f"Invalid SMILES at input row {i}. No rows were dropped.")
        if self.archive and (
            self.n != spec["row_count"]
            or self.df.p_np.value_counts().to_dict()
            != {int(k): v for k, v in spec["class_counts"].items()}
        ):
            raise ValueError("The fixed dataset does not have the archived class counts.")
        self.data = self.out / "analysis_input.csv"
        if self.data.resolve() == source.resolve():
            raise ValueError("Keep input files outside the results directory.")
        csv = self.df.to_csv(index=False, lineterminator="\n").encode()
        state = {
            "dataset": self.name,
            "ordered_input_sha256": digest(csv),
            "circuit": self.circuit,
            "source": self.profile["source"],
        }
        marker = self.out / "dataset_identity.json"
        if marker.exists() and load(marker) != state:
            raise ValueError("Dataset, order or circuit changed. Set output_dir to a new folder.")
        if not marker.exists() and any(
            p for p in self.out.glob("*.csv") if not p.name.startswith("step9_")
        ):
            raise ValueError("Select a fresh output directory to avoid mixing results.")
        save(marker, state)
        if not self.data.exists() or self.data.read_bytes() != csv:
            self.data.write_bytes(csv)
        self.inputs["source_csv"] = digest(source.read_bytes())
        self.inputs[self.data.name] = digest(csv)

    def prepare_splits(self, kind):
        import numpy as np
        from sklearn.model_selection import StratifiedShuffleSplit

        spec = self.setup["split_sets"][kind]
        count = spec["n_splits"]
        y = self.df.p_np.to_numpy()
        self.split_file = self.out / f"splits_{kind}.json"
        if self.archive:
            path = ROOT / spec["path"]
            check_archive(path, spec["sha256"])
            folds = load(path)
        else:
            folds = None
        if not self.archive or self.number == 2:
            params = {key: spec[key] for key in ("n_splits", "test_size", "random_state")}
            if self.number == 2 and any(self.settings[k] != v for k, v in params.items()):
                raise ValueError("Split settings disagree between fixed_setup and run config.")
            splitter = StratifiedShuffleSplit(**params)
            generated = [
                {"split": i, "train_idx": tr.tolist(), "test_idx": te.tolist()}
                for i, (tr, te) in enumerate(splitter.split(self.df, y))
            ]
            if folds is not None and folds != generated:
                raise ValueError("Regenerated splits differ from the archived row indices.")
            folds = generated
        if len(folds) != count or count < 2:
            raise ValueError("Wrong number of train/test splits.")
        self.n_test = math.ceil(self.n * spec["test_size"])
        self.n_train = self.n - self.n_test
        self.splits = []
        for i, fold in enumerate(folds):
            tr, te = (np.asarray(fold[k]) for k in ("train_idx", "test_idx"))
            if (
                fold.get("split") != i
                or tr.shape != (self.n_train,)
                or te.shape != (self.n_test,)
                or tr.dtype.kind not in "iu"
                or te.dtype.kind not in "iu"
                or not np.array_equal(np.sort(np.r_[tr, te]), np.arange(self.n))
                or len(np.unique(y[tr])) != 2
                or len(np.unique(y[te])) != 2
                or (self.archive and y[te].sum() != spec["test_per_class"])
            ):
                raise ValueError(f"Invalid train/test partition or missing class in split {i}.")
            self.splits.append((tr, te))
        if self.split_file.exists() and load(self.split_file) != folds:
            raise ValueError("Split assignments changed. Choose a new output directory.")
        if not self.split_file.exists():
            self.split_file.write_text(json.dumps(folds), encoding="utf-8")
        self.inputs[self.split_file.name] = digest(self.split_file.read_bytes())
        self.folds = folds
        print(f"Verified {count} partitions with {self.n_train} train and {self.n_test} test rows.")

    def prepare_raw(self):
        cached = ROOT / self.profile["raw_csv"]
        self.raw = self.out / "BBBP.csv"
        url = self.setup["datasets"]["raw_BBBP"]["url"]
        if cached.exists():
            data = cached.read_bytes()
        elif self.raw.exists():
            data = self.raw.read_bytes()
        else:
            print(f"Downloading {url}")
            with urlopen(url, timeout=60) as response:
                data = response.read()
        if digest(data) != self.profile["raw_sha256"]:
            # Git can check out CSVs with Windows line endings.
            data = data.replace(b"\r\n", b"\n")
            if digest(data) != self.profile["raw_sha256"]:
                raise ValueError("Raw BBBP file differs from the recorded download. Check the source.")
        if cached.resolve() != self.raw.resolve():
            self.raw.write_bytes(data)
        self.inputs["BBBP.csv"] = digest(data)

    def morgan(self, smiles):
        """Compute the same bit vectors as the original radius-2 Morgan API."""
        import numpy as np
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        spec = self.settings["forest_input"]
        fp = rdFingerprintGenerator.GetMorganGenerator(radius=spec["radius"], fpSize=spec["n_bits"])
        return np.array([np.array(fp.GetFingerprint(Chem.MolFromSmiles(s))) for s in smiles])

    def svm(self, **changes):
        from sklearn.svm import SVC

        cfg = self.settings["svm_outer" if self.number == 6 else "svm"]
        params = {
            k: cfg[k] for k in ("C", "kernel", "gamma", "probability", "random_state") if k in cfg
        }
        params.update(changes)
        return SVC(**params)

    def forest(self):
        from sklearn.ensemble import RandomForestClassifier

        cfg = self.settings["forest"]
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"], random_state=cfg["random_state"]
        )

    def receipt(self, script):
        outputs = {}
        for filename in self.run["output_files"]:
            key = Path(filename).name.replace("step7_fixed_250_", f"step7_{self.name}_")
            if self.number == 1 and not self.archive:
                key = self.data.name
            outputs[key] = digest((self.out / key).read_bytes())
        if self.number in (4, 5):
            chart = self.out / f"baseline_histogram_{len(self.splits)}_splits.png"
            outputs[chart.name] = digest(chart.read_bytes())
        folder = self.out / "runs"
        folder.mkdir(exist_ok=True)
        spec = None
        if self.run["split_set"]:
            base = self.setup["split_sets"][self.run["split_set"]]
            spec = {k: base[k] for k in ("generator", "random_state", "n_splits", "test_size")}
            spec.update(dataset=self.name, path=self.split_file.name)
        record = {
            "profile": self.profile,
            "run_template": self.run,
            "circuit": self.circuit,
            "split_spec": spec,
            "rows": getattr(self, "n", None),
            "n_train": getattr(self, "n_train", None),
            "n_test": getattr(self, "n_test", None),
            "input_sha256": self.inputs,
            "archived_input_commits": self.archived_inputs,
            "output_sha256": outputs,
            "python": platform.python_version(),
            "packages": package_versions(),
            "git_commit": commit(),
            "code_sha256": {p.name: digest(p.read_bytes()) for p in (script, Path(__file__))},
        }
        save(folder / (self.run["run"] + ".json"), record)
        print(f"Results saved in {self.out}")


def launch(script, main):
    script = Path(script).resolve()
    number = int(script.name[:2])
    parser = argparse.ArgumentParser(description=script.stem)
    parser.add_argument("--config", type=Path, default=DEFAULT, help="Dataset profile JSON")
    if number in (2, 3):
        parser.add_argument("--splits", choices=["10", "100", "both"], default="both")
    args = parser.parse_args()
    profile = load(args.config)
    variant = getattr(args, "splits", None)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("QISKIT_PARALLEL", "FALSE")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    for kind in ["10", "100"] if variant == "both" else [variant]:
        exp = Experiment(profile, number, kind)
        previous = Path.cwd()
        try:
            os.chdir(exp.out)
            main(exp)
            exp.receipt(script)
        finally:
            os.chdir(previous)
