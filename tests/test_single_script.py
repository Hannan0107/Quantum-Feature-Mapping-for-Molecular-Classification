"""Run individual scripts against a fresh output folder."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_all.py"


class SingleScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "separate output"
        self.profile = json.loads((ROOT / "experiments/original.json").read_text())

    def select(self, *args):
        self.profile["output_dir"] = str(self.out)
        path = self.folder / "dataset profile.json"
        path.write_text(json.dumps(self.profile))
        return subprocess.run(
            [sys.executable, str(RUNNER), "--config", str(path), *args],
            text=True, capture_output=True,
        )

    def test_summary_alone_matches_archived_tables(self):
        result = self.select("--script", "14")
        self.assertEqual(result.returncode, 0, result.stderr)
        records = list((self.out / "runs").glob("*.json"))
        self.assertEqual([p.name for p in records], ["14_paired_model_comparison.json"])
        record = json.loads(records[0].read_text())
        self.assertEqual(len(record["archived_input_commits"]), 5)
        for filename in ("step10_model_comparison.csv", "step10_paired_results.csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(self.out / filename), pd.read_csv(ROOT / "results" / filename),
                # The archived Colab SciPy and the locked runtime differ in
                # the t quantile at the eleventh decimal of the CI endpoints.
                check_dtype=False, rtol=0, atol=1e-10,
            )

    def test_local_input_has_priority(self):
        # Initialize the separate dataset folder, then make a local copy of the baseline.
        self.assertEqual(self.select("--script", "02", "--splits", "10").returncode, 0)
        name = "baseline_test_metrics_100_splits.csv"
        (self.out / name).write_bytes((ROOT / "results" / name).read_bytes())
        result = self.select("--script", "07")
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.out / "runs/07_decision_rule_inputs.json").read_text())
        self.assertIn(name, record["input_sha256"])
        self.assertNotIn(name, record["archived_input_commits"])
        self.assertFalse((self.out / "runs/05_baseline_100_splits.json").exists())

    def test_custom_never_uses_fixed_baseline(self):
        csv = self.folder / "clean.csv"
        rows = pd.read_csv(ROOT / "data/original_250_BBBP_molecules.csv").iloc[:60]
        rows.to_csv(csv, index=False)
        self.profile.update(source="custom", name="trial", csv=str(csv),
                            smiles_column="smiles", label_column="p_np")
        result = self.select("--script", "09")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Run script 05 with this dataset's config", result.stderr)
        self.assertFalse((self.out / "runs").exists())

    def test_list_and_invalid_choices_start_no_scripts(self):
        listing = self.select("--list")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertEqual(len(listing.stdout.splitlines()), 14)
        for args in [("--script", "15"), ("--script", "06", "--splits", "10"),
                     ("--script", "02", "--comparison-only")]:
            self.assertNotEqual(self.select(*args).returncode, 0)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
