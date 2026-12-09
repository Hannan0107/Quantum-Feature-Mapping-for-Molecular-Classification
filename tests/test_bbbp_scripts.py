"""Small offline tests. These do not run the long model searches."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _experiment import Experiment, load


class ScriptChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.profile = load(ROOT / "experiments/original.json")
        self.profile["output_dir"] = str(self.folder / "results")

    def test_numbered_scripts_are_plain_python(self):
        files = sorted((ROOT / "scripts").glob("[0-9][0-9]_*.py"))
        self.assertEqual([int(p.name[:2]) for p in files], list(range(1, 15)))
        for path in files:
            text = path.read_text(encoding="utf-8")
            compile(text, str(path), "exec")
            for token in (
                "get_ipython(",
                "google.colab",
                "pip install",
                "IPython.display",
                "display(",
            ):
                self.assertNotIn(token, text, path.name)

    def test_regenerated_splits(self):
        test_sets = set()
        for kind in ("10", "100"):
            exp = Experiment(self.profile, 2, kind)
            self.assertEqual(len(exp.splits), int(kind))
            self.assertEqual((exp.n_train, exp.n_test), (200, 50))
            self.assertEqual(exp.folds, load(ROOT / "splits" / f"splits_{kind}.json"))
            test_sets.update(tuple(sorted(te)) for _, te in exp.splits)
        self.assertEqual(len(test_sets), 110)

    def test_new_columns_unbalanced_data_and_order_guard(self):
        frame = pd.read_csv(ROOT / "data/original_250_BBBP_molecules.csv")
        frame = pd.concat([frame[frame.p_np == 1].head(31), frame[frame.p_np == 0].head(20)])
        frame = frame.rename(columns={"smiles": "structure", "p_np": "target"})
        source = self.folder / "trial.csv"
        frame.to_csv(source, index=False)
        self.profile.update(
            name="trial",
            source="custom",
            csv=str(source),
            smiles_column="structure",
            label_column="target",
        )
        exp = Experiment(self.profile, 2, "100")
        self.assertEqual((exp.n_train, exp.n_test), (40, 11))
        self.assertEqual(len(exp.df), 51)
        self.assertEqual(Experiment(self.profile, 5).folds, exp.folds)
        frame.iloc[::-1].to_csv(source, index=False)
        with self.assertRaisesRegex(ValueError, "order"):
            Experiment(self.profile, 5)

    def test_corrupted_split_is_rejected(self):
        exp = Experiment(self.profile, 2, "10")
        folds = exp.folds
        folds[0]["test_idx"][0] = folds[0]["train_idx"][0]
        exp.split_file.write_text(json.dumps(folds), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "assignments changed"):
            Experiment(self.profile, 4)


if __name__ == "__main__":
    unittest.main()
