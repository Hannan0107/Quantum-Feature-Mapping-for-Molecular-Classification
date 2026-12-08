# BBBP reproducibility records

Place this folder next to the existing `data/`, `splits/` and `notebooks/` directories in the `bbbp-model-comparison` branch. It contains the fixed test setup and settings for the experiments in notebooks 01–14. The saved dataset and both split files already live in the repository.

## Fixed test setup

`fixed_setup.json` identifies the exact molecule CSV, both split files, and the circuit definitions. The CSV row order is part of the setup. The split files contain zero-based positions into that order. The 10-split generator used seed 42 and the additional 100-split generator used seed 43. Regenerating with these settings reproduced every training and test index in order for both files. Each round contains 100 examples per class in training and 25 per class in testing.

From the repository root run:

```bash
python configs/verify_setup.py
```

The check reads the committed files, compares their SHA-256 hashes and checks the partitions. Hashes are for the exact Git file bytes, including line endings. If a checkout changes line endings, use the files as stored in Git for the byte-level check.

## Which file goes with my experiment?

Each JSON under `runs/` describes one notebook experiment and points to its code and shared setup. The 10-split and 100-split variants of notebooks 02 and 03 have separate files. One record covers the listed splits, model arms and seeds evaluated together. An empty seed object means the step itself draws no random samples. A null shot count means the step itself does not sample a circuit.

| Notebook | Configuration under `configs/runs/` |
|---|---|
| 01, fixed dataset | `01_prepare_dataset.json` |
| 02, split generation | `02_generate_10_splits.json`, `02_generate_100_splits.json` |
| 03, inner validation | `03_validate_10_splits.json`, `03_validate_100_splits.json` |
| 04, publication baseline | `04_baseline_10_splits.json` |
| 05, comparison baseline | `05_baseline_100_splits.json` |
| 06, hyperparameter sensitivity | `06_hyperparameter_sensitivity.json` |
| 07, decision-rule inputs | `07_decision_rule_inputs.json` |
| 08, size controls | `08_size_only_control.json` |
| 09, classical 77-feature controls | `09_classical_77_features.json` |
| 10, circuit without bond gates | `10_no_rxx_control.json` |
| 11, encoding collisions | `11_encoding_collisions.json` |
| 12, atom renumbering | `12_atom_ordering_sensitivity.json` |
| 13, Table IV repeat-run stability | `13_repeat_run_stability.json` |
| 14, final paired comparison | `14_paired_model_comparison.json` |

Dataset and split paths starting with `data/` or `splits/` are relative to the repository root. Other result filenames match the working-directory paths in the notebooks. Notebook 12's historical baseline check is optional. Notebook 13 has its ten ordered SMILES in its own JSON. Notebook 14 reads previously generated metrics.

## Historical evidence

These JSONs were reconstructed from the notebook code at commit `44724bd224bf2a78d9df4fe9e2f2ce1fdab2fe09`. The `source_commit` field identifies this verifiable snapshot. The original Colab execution commit is left null unless separately established. Keep the original `step6_no_rxx_config.json`, `step7_collision_config.json`, and `step8_config.json` alongside the results. They contain package versions and input hashes written during those runs.

## For the next run

Run from the checkout containing the notebook and these configs. Update the appropriate run config to match any changed settings. The existing notebooks still read their own constants. Having them load model settings directly from JSON is a separate change. To record a new execution, run this in the same Python kernel immediately after the experiment, with the working directory set to the one containing the input files:

```python
from configs.save_run import save_run

record = save_run("configs/runs/05_baseline_100_splits.json")
print(record)
```

This example assumes the repository root is on the Python import path. Colab users running the notebooks from a separate directory can add the checkout to `sys.path` and pass an absolute configuration path. Use `workdir=` for the experiment directory and `files_used=` to specify actual input locations if needed. For example, `files_used={"splits/splits_100.json": "/actual/path/splits_100.json"}`. A URL that was read directly has no local hash unless you supply its exact cached file. The helper records the time, package versions, input hashes, checkout revision, and notebook hash, then writes a uniquely named JSON to `run_records/`. Download it with the results from that run.
