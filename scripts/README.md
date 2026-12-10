# Run the BBBP experiments from Python

The 14 numbered scripts correspond to the 14 files in `notebooks/` on the
`bbbp-model-comparison` branch. The scripts run with ordinary Python. No
Jupyter, Colab login, IBM account or quantum hardware is involved.

## Start on Windows

Use 64-bit Python 3.12 with the Windows Python launcher. Open CMD and clone the branch.

```bat
git clone --branch bbbp-model-comparison --single-branch https://github.com/Hannan0107/Quantum-Feature-Mapping-for-Molecular-Classification.git BBBP
cd BBBP
```

Open CMD in that folder. The first command creates the local
`.venv-bbbp` environment, installs the locked packages and checks the input CSV
and both sets of splits. It saves split copies without training any models.

```bat
run_bbbp.cmd --check
```

Choose one of the next two commands. To reproduce the nine-model table only, run

```bat
run_bbbp.cmd --comparison-only
```

To run all 14 scripts in order, including the longer validation and sensitivity
experiments, run

```bat
run_bbbp.cmd
```

The full run already includes the comparison. Results appear in
`results/fixed_250/`. Open `step10_model_comparison.csv` for the summary and
`step10_paired_results.csv` for the 900 model-by-split rows.
Rerunning a script in the same folder replaces that script's outputs.
Choose a fresh `output_dir` in the profile to preserve previous results.

## Use another dataset

1. Save the cleaned CSV as `data/cleaned_BBBP.csv` or set its path in a copy of
   `experiments/cleaned.example.json`. Set `smiles_column` and `label_column`
   to the actual headers. JSON accepts Windows paths written with forward slashes.
2. Keep a distinct name and output folder for each dataset. The custom profile
   keeps all rows in order. It does not apply the 250-row sampling step.
   Each row needs a valid nonempty SMILES and a binary 0 or 1 label. Both
   classes must be represented in each training and test partition.
3. Run the checks and then the comparison from the same repository folder.

```bat
run_bbbp.cmd --config experiments\cleaned.example.json --check
run_bbbp.cmd --config experiments\cleaned.example.json --comparison-only
```

Omit `--comparison-only` to include the other analyses. The new profile creates
its own stratified splits and its own reference scores. All methods for that
profile use identical row assignments. The corrected standard error uses the
actual test and training sizes. The raw collision comparison in 11 still uses
raw BBBP and the independent repeatability study in 13 still uses the ten
Table IV molecules.

## Run one script or use a different operating system

To see the available scripts, run `run_bbbp.cmd --list`. For one analysis,
pass its number, for example `run_bbbp.cmd --script 09`. On a configured Python
environment, `python scripts/run_all.py --script 09` does the same.
Add `--config experiments/cleaned.example.json` to use the cleaned dataset.
For scripts 02 and 03 you can also choose a split set, for example
`run_bbbp.cmd --script 02 --splits 10`.

On the fixed dataset, scripts read prerequisites from this profile’s run folder
or from the published `results/` files. Each run record names the archived
inputs it used. On a cleaned dataset, generate the prerequisite outputs listed
below under the same profile. Selecting a number runs only that script.

You can also run its Python file directly.

```bat
.venv-bbbp\Scripts\python.exe scripts\04_baseline_reproduction_10_splits.py
.venv-bbbp\Scripts\python.exe scripts\03_svm_rf_validation.py --splits 100
```

Scripts 02 and 03 default to both split sets. Their `--splits` choices are
`10`, `100` and `both`. Every numbered script accepts `--config` with a dataset
profile.

On Linux or macOS with Python 3.12, run

```sh
python3.12 -m venv .venv-bbbp
.venv-bbbp/bin/python -m pip install -r requirements-lock.txt
.venv-bbbp/bin/python -m pip check
.venv-bbbp/bin/python scripts/run_all.py --check
.venv-bbbp/bin/python scripts/run_all.py --comparison-only
```

## What each script does

| Script | Analysis | Main output or prerequisite |
|---|---|---|
| 01 | Verify the original sample from raw BBBP or load the supplied custom CSV | Ordered input and labels |
| 02 | Generate and verify train/test assignments | 10 and 100 split files |
| 03 | Validate SVM C values and a forest on training rows only | Two validation CSVs |
| 04 | Reproduce the 10-split baseline | Test metrics and PNG plots |
| 05 | Compute the 100-split baseline | Simulator and Morgan forest scores |
| 06 | Explore sensitivity to candidate settings | Inner scores and exploratory outer scores |
| 07 | Compute the decision-rule inputs | Requires 05 |
| 08 | Test heavy atoms and CZ counts | Requires 05 |
| 09 | Fit two classical models to 77 circuit angles | Requires 05 and writes the feature CSV |
| 10 | Remove all RXX gates | Requires 05 |
| 11 | Check encoding collisions | Requires 09 and raw BBBP |
| 12 | Compare original atom order with five shuffled orders | Checks the 05 baseline when present |
| 13 | Repeat the ten Table IV simulations | Fingerprints and stability tables |
| 14 | Compare nine models by paired split | Requires 05, 08, 09, 10 and 12 |

## Configuration and reproducibility

- `experiments/original.json` is the default profile. It points to the existing
  `BBBP_fixed_setup_configs/configs/` directory. If you move that directory,
  update `config_dir` in your profiles. Paths in the profiles resolve from the
  repository root.
- `fixed_setup.json` provides the archived input hashes, split definitions,
  circuit constants and raw dataset URL. The numbered JSON files in `runs/`
  supply the experiment settings, including shots, seeds, model parameters and
  decision margins. The historical metadata, comments and output descriptions
  remain documentation. The circuit design, model families and output schemas
  are fixed by the scripts.
- The original CSV and split files stay untouched. Script 02 regenerates the
  index lists and compares every position to the archive. Custom datasets
  get new splits with the same seeds and fraction. A row-order or split mismatch
  stops the run. Use one output directory per configuration.
- A complete run writes 16 records under the selected output folder's `runs/`
  directory. Each includes its template, dataset profile, actual fold sizes
  when applicable, package versions, input and output hashes, script hashes
  and the Git commit if available. The historical template describes the
  original notebook. The profile and actual sizes describe the current run.
- The full original run downloads raw BBBP from DeepChem if needed. You can
  use the supplied copy at `results/BBBP.csv`. Its SHA-256 is checked.
  The comparison-only path needs no dataset download after cloning the branch.
- `requirements.txt` lists direct dependencies. `requirements-lock.txt` records
  the full environment used for testing on Linux with Python 3.12. Windows
  x64 wheels were checked through pip dependency resolution. These versions
  are a tested environment for the converted code. The original Colab
  versions are unknown.
- Script 06 retains the notebook's pooled hyperparameter search. Rows held out
  in one split can contribute to selection through another split. Treat the
  tuned forest score as exploratory. Script 14 excludes it. The baseline
  SVM retains the paper's fixed C of 10.
- Run the quick offline tests after installation with
  `.venv-bbbp\Scripts\python.exe -m unittest discover -s tests -p test_bbbp_scripts.py -v`.
  They check the conversion, split reproduction, nonstandard input columns,
  changed row order and detection of a corrupted split.

## Reference check

The archived 250-row setup gave 0.7520 simulator accuracy on 10 splits and
0.7588 on 100. The 100-split Morgan forest gave 0.7152 and the 77-feature
forest gave 0.7846. These are checks for the archived data only.
Numerical differences can occur across platforms and software versions.

When adding the new files to Git, stage the scripts, profiles, requirements,
tests, Windows launcher and this guide. Keep the local virtual environment,
Python caches and trial data out of the commit.

The numbered scripts are derived from the repository's MIT-licensed notebooks
at commit `291a85fd2b9209d320bd9d3d9087c80773b6c00e`.
See the repository LICENSE for the copyright and permission notice.
