# BBBP model comparison

[View the saved results](notebooks/14_paired_model_comparison_100_splits.ipynb) · [Run the comparison](#quick-start) · [Use a cleaned dataset](#use-a-cleaned-dataset) · [Browse all 14 scripts](scripts/README.md#what-each-script-does)

How much does simulating a quantum circuit help predict whether a molecule crosses the blood–brain barrier? The `bbbp-model-comparison` branch compares a 12-qubit simulator with classical models that use molecular fingerprints, molecule size, or the same angles supplied to the circuit.

Across 100 shared train/test splits, a Random Forest trained directly on the 77 circuit angles averaged **78.46% accuracy**. The simulator followed by a support vector machine (SVM) averaged **75.88%**. The difference of 2.58 percentage points falls within the study’s [three-point matching band](#reference-results).

## Quick start

Use **Python 3.12** and Git. The comparison runs locally with Qiskit Aer. You can run it without Jupyter, an IBM Quantum account, or access to quantum hardware.

Clone this branch and run all subsequent commands from the repository root.

```sh
git clone --branch bbbp-model-comparison --single-branch https://github.com/Hannan0107/Quantum-Feature-Mapping-for-Molecular-Classification.git BBBP
cd BBBP
```

### Run one script

From the repository root on Windows, list the scripts or run one by its number.

```bat
run_bbbp.cmd --list
run_bbbp.cmd --script 09
```

Script 09 trains the classical models on 77 circuit features. Script 14 builds the final
comparison table. Each command starts only the selected analysis. On the fixed dataset,
it reads any prerequisite tables from the current run folder first, then from the saved
study results in `results/`. New output goes to `results/fixed_250/`.

After installing the dependencies, the same selection works with Python on any platform.

```sh
python scripts/run_all.py --script 14
python scripts/run_all.py --script 02 --splits 10
python scripts/run_all.py --script 05 --config experiments/cleaned.example.json
```

The last example runs the 100-split baseline on the cleaned CSV. For cleaned data,
scripts 07–10 use that dataset’s baseline from 05, script 11 needs its 77-feature file
from 09, and script 14 needs the results of 05, 08, 09, 10 and 12. Each of those scripts
can be run individually.

### Windows Command Prompt

With the Windows Python launcher (`py`) installed, run

```bat
run_bbbp.cmd --check
run_bbbp.cmd --comparison-only
```

The [Windows launcher](run_bbbp.cmd) creates a virtual environment in `.venv-bbbp` and installs the pinned dependencies. The first command verifies the input data and both split sets. Look for `Dataset and split checks passed.` The second command trains the models and builds the comparison table.

### Linux or macOS

```sh
python3.12 -m venv .venv-bbbp
.venv-bbbp/bin/python -m pip install -r requirements-lock.txt
.venv-bbbp/bin/python -m pip check
.venv-bbbp/bin/python scripts/run_all.py --check
.venv-bbbp/bin/python scripts/run_all.py --comparison-only
```

### Run all 14 scripts

To run the full study, omit `--comparison-only` from the last command above. On Windows, run `run_bbbp.cmd`. On Linux or macOS, run `.venv-bbbp/bin/python scripts/run_all.py`.

The full run includes the comparison, hyperparameter checks, encoding collisions, and repeated simulations. It uses the archived raw BBBP CSV and downloads [raw BBBP from DeepChem](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv) if that copy is missing. The comparison alone uses the data included in this branch.

## Where to find the results

Open **`results/fixed_250/step10_model_comparison.csv`** after the run. Git ignores generated results, so this folder appears locally when you run the scripts.

| Output under `results/fixed_250/` | Contents |
| --- | --- |
| `step10_model_comparison.csv` | Nine methods, five mean metrics, paired accuracy gaps, intervals, and verdicts |
| `step10_paired_results.csv` | 900 rows covering nine methods across 100 splits |
| `baseline_test_metrics_100_splits.csv` | Simulator and Morgan fingerprint scores for each split |
| `runs/` | JSON records of settings, package versions, file hashes, and the Git commit when available |

Rerunning an experiment in the same output folder replaces its files. Set a new `output_dir` in the dataset profile to keep a separate run.

## Reference results

The [fixed dataset](data/original_250_BBBP_molecules.csv) contains 250 rows, with 125 per class. Each stratified split assigns 200 rows to training and 50 to testing. The [10-split reproduction](notebooks/04_baseline_reproduction_10_splits.ipynb) gave **75.20%** mean simulator accuracy. The table below uses the separate [100-split comparison](notebooks/14_paired_model_comparison_100_splits.ipynb).

| Method | Mean test accuracy | Mean ROC AUC |
| --- | ---: | ---: |
| Quantum simulator + RBF SVM | 75.88% | 0.8158 |
| Morgan fingerprints + Random Forest | 71.52% | 0.7948 |
| Heavy-atom count + logistic regression | 58.78% | 0.6114 |
| CZ-gate count + logistic regression | 54.24% | 0.5351 |
| Both counts + logistic regression | 60.42% | 0.6299 |
| 77 circuit angles + RBF SVM | 74.90% | 0.8019 |
| 77 circuit angles + Random Forest | 78.46% | 0.8432 |
| Simulator without RXX gates | 64.66% | 0.7016 |
| Shuffled atom order, averaged over five seeds | 55.61% | 0.5758 |

The reference model uses 1,024 shots per molecule to produce 4,096 outcome frequencies. The 77-angle models use the inputs to the circuit directly. Each method uses the same train/test assignments so that scores can be compared split by split.

The corrected 95% interval for the 77-angle Random Forest’s accuracy minus simulator accuracy spans **−3.28 to +8.44 percentage points**. The matching rule describes the observed mean gap. It does not establish statistical equivalence or superiority. See the [decision thresholds](BBBP_fixed_setup_configs/configs/runs/14_paired_model_comparison.json) and [paired comparison code](scripts/14_paired_model_comparison_100_splits.py).

## Use a cleaned dataset

1. Save your CSV as `data/cleaned_BBBP.csv`. The default headers are `smiles` for the molecule and `p_np` for its binary label.
2. Open the [cleaned dataset profile](experiments/cleaned.example.json). Adjust `csv`, `smiles_column`, and `label_column` if needed. Give each dataset its own `name` and `output_dir`.
3. Run the checks and comparison with that profile. No Python edits are required.

```bat
run_bbbp.cmd --config experiments\cleaned.example.json --check
run_bbbp.cmd --config experiments\cleaned.example.json --comparison-only
```

On Linux or macOS, use `.venv-bbbp/bin/python scripts/run_all.py` in place of `run_bbbp.cmd` and use forward slashes in the profile path.

The scripts keep all rows in their supplied order, generate new stratified splits, and recompute the baseline for the new dataset. Invalid SMILES or missing labels stop the run. The example profile writes to `results/cleaned/`.

## Branch guide

| Location | What you’ll find |
| --- | --- |
| [Notebooks](notebooks/) | The 14 experiments with saved outputs |
| [Python scripts](scripts/) and [script guide](scripts/README.md#what-each-script-does) | Command-line versions, individual commands, and prerequisites |
| [Data](data/) and [splits](splits/) | The fixed 250-row CSV and both sets of train/test indices |
| [Dataset profiles](experiments/) | Input paths, column names, and output folders |
| [Fixed setup](BBBP_fixed_setup_configs/configs/fixed_setup.json) and [run configurations](BBBP_fixed_setup_configs/configs/runs/) | Circuit constants, seeds, model settings, and decision margins |
| [Dependency lock](requirements-lock.txt) and [tests](tests/test_bbbp_scripts.py) | Pinned package versions and checks for data and split integrity |

## Original study

The notebooks at the repository root cover the original hardware and multi-dataset experiments. The numbered notebooks in [notebooks/](notebooks/) cover this BBBP follow-up. See the [original paper README](https://github.com/Hannan0107/Quantum-Feature-Mapping-for-Molecular-Classification/blob/87c0a11a078e57f0ef535f21df66cf78052a962c/README.md) for the authors, hardware setup, and original experiment guide.

[MIT License](LICENSE)
