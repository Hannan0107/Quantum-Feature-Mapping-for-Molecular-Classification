"""Command-line version of notebooks/10_no_rxx_control.ipynb."""

from _experiment import launch


def main(exp):
    import hashlib
    import json
    from importlib.metadata import version
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from qiskit import QuantumCircuit
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    from rdkit import Chem
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # 1. Settings from the original simulator experiment
    DATA_FILE = exp.data.name
    SPLITS_FILE = exp.split_file.name
    OUTPUT_FILE = exp.run["output_files"][0]
    ALPHA = exp.circuit["alpha"]
    N_QUBITS = exp.circuit["n_qubits"]
    SHOTS = exp.shots
    SEED = exp.seeds["aer"]
    EN_MAP = exp.circuit["electronegativity"]
    df = exp.df
    y = df["p_np"].to_numpy()
    splits = exp.splits

    print(f"Loaded {len(df)} molecules and {len(splits)} verified splits.")

    # 3. Build one circuit directly from one SMILES string.
    # This is the experimental change: keep the RY gates and omit the RXX gates.
    def build_no_rxx_circuit(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        circuit = QuantumCircuit(N_QUBITS)

        # Preserve the original atom order and electronegativity fallback.
        values = [
            EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            for atom in mol.GetAtoms()
        ]

        # First 10 atoms: same individual rotations as the original circuit.
        for qubit, en in enumerate(values[:10]):
            circuit.ry(ALPHA * en**2, qubit)

        # Remaining atoms: same two summary rotations as the original circuit.
        tail = values[10:]
        for qubit, group in [(10, tail[0::2]), (11, tail[1::2])]:
            if group:
                circuit.ry((ALPHA / 2) * sum(group), qubit)

        # The original circuit applied RXX gates here. Step 6 measures immediately.
        circuit.measure_all()
        return circuit

    circuits = [build_no_rxx_circuit(smiles) for smiles in df["smiles"]]

    assert all(circuit.count_ops().get("rxx", 0) == 0 for circuit in circuits)
    print(f"Built {len(circuits)} circuits with zero RXX gates.")
    print("First circuit's operations:", dict(circuits[0].count_ops()))

    # 4. Simulate each molecule once using 1,024 shots.
    # The SVM input is the measured outcome frequencies, just as in the baseline.
    print("Running simulator...", flush=True)

    sampler = AerSampler(seed=SEED)
    job = sampler.run([(circuit,) for circuit in circuits], shots=SHOTS)
    simulation_results = job.result()

    if len(simulation_results) != len(df):
        raise ValueError("Expected one simulator result per molecule.")

    X_no_rxx = np.zeros((len(df), 2**N_QUBITS), dtype=float)

    for row_id, result in enumerate(simulation_results):
        counts = result.data.meas.get_counts()
        total = sum(counts.values())

        if total != SHOTS:
            raise ValueError(f"Molecule {row_id} returned {total} shots; expected {SHOTS}.")

        for bitstring, count in counts.items():
            outcome = int(bitstring, 2)
            X_no_rxx[row_id, outcome] = count / total

    assert np.allclose(X_no_rxx.sum(axis=1), 1.0)
    print("SVM input shape:", X_no_rxx.shape)

    # 5. Train the same RBF SVM on each saved split.
    rows = []

    for split_id, (train, test) in enumerate(splits):
        model = make_pipeline(
            StandardScaler(),
            exp.svm(),
        )

        # Both scaling and model fitting use only the outer training rows.
        model.fit(X_no_rxx[train], y[train])

        predicted = model.predict(X_no_rxx[test])
        probability = model.predict_proba(X_no_rxx[test])[:, 1]
        truth = y[test]

        rows.append(
            {
                "Split": split_id,
                "Method": "Quantum simulator without RXX",
                "Accuracy": accuracy_score(truth, predicted),
                "Precision": precision_score(truth, predicted, zero_division=0),
                "Recall": recall_score(truth, predicted, zero_division=0),
                "F1-Score": f1_score(truth, predicted, zero_division=0),
                "AUC-ROC": roc_auc_score(truth, probability),
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_FILE, index=False)

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    print("\nStep 6 test metrics across 100 splits:")
    print(results[metrics].agg(["mean", "std"]).round(4).to_string())
    print(f"\nSaved {len(results)} per-split results to {OUTPUT_FILE}")

    # 6. Record the inputs and settings used for this run.
    config = {
        "experiment": "Step 6: original atom rotations with all RXX gates removed",
        "alpha": ALPHA,
        "electronegativity": EN_MAP,
        "fallback_electronegativity": exp.circuit["unknown_element_fallback"],
        "qubits": N_QUBITS,
        "shots": SHOTS,
        "simulator_seed": SEED,
        "svm": exp.settings["svm"],
        "input_file_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in [DATA_FILE, SPLITS_FILE]
        },
        "versions": {
            package: version(package)
            for package in ["rdkit", "qiskit", "qiskit-aer", "scikit-learn", "numpy", "pandas"]
        },
    }

    with open("step6_no_rxx_config.json", "w") as file:
        json.dump(config, file, indent=2)

    from scipy.stats import t

    control = pd.read_csv("step6_no_rxx_test_metrics_100_splits.csv")
    baseline = pd.read_csv(exp.input_paths["baseline_test_metrics_100_splits.csv"])

    reference = baseline.loc[
        baseline["Method"] == "Quantum Simulator", ["Split", "Accuracy"]
    ].rename(columns={"Accuracy": "Original simulator accuracy"})

    # Both files must have one row for every split ID from 0 through 99.
    expected_ids = list(range(len(exp.splits)))
    for name, table in [("Step 6", control), ("Original simulator", reference)]:
        if sorted(table["Split"].tolist()) != expected_ids:
            raise ValueError(f"{name} needs exactly one result per split ID 0–99.")

    # Pair scores by split ID, even if the files store their rows in different orders.
    paired = control.merge(reference, on="Split", validate="one_to_one").sort_values("Split")

    for column in ["Accuracy", "Original simulator accuracy"]:
        if not paired[column].between(0, 1).all():
            raise ValueError(f"Missing or invalid accuracy in {column}.")

    paired["Accuracy difference"] = paired["Accuracy"] - paired["Original simulator accuracy"]
    paired.to_csv("step6_no_rxx_paired_splits.csv", index=False)

    def verdict(gap, margin):
        gap = round(float(gap), 12)
        if gap > margin:
            return "exceeds"
        if gap >= -margin:
            return "matches"
        if gap >= exp.settings["comparison"]["clearly_worse_below"]:
            return "inconclusive"
        return "clearly worse"

    d = paired["Accuracy difference"].to_numpy()
    mean_gap = d.mean()
    sd = d.std(ddof=1)
    corrected_se = sd * np.sqrt(1 / len(d) + exp.n_test / exp.n_train)
    half_width = (
        t.ppf((1 + exp.settings["comparison"]["confidence_level"]) / 2, df=len(d) - 1)
        * corrected_se
    )

    summary = pd.DataFrame(
        [
            {
                "Method": "Quantum simulator without RXX",
                "Mean accuracy": paired["Accuracy"].mean(),
                "Mean AUC-ROC": paired["AUC-ROC"].mean(),
                "Original simulator mean accuracy": paired["Original simulator accuracy"].mean(),
                "Mean difference": mean_gap,
                "SD of differences": sd,
                "Corrected SE": corrected_se,
                "95% lower": mean_gap - half_width,
                "95% upper": mean_gap + half_width,
                "Splits better than original": int(np.sum(d > 1e-12)),
                f"Verdict at {exp.smaller:.2f}": verdict(mean_gap, exp.smaller),
                f"Primary verdict at {exp.primary:.2f}": verdict(mean_gap, exp.primary),
                f"Verdict at {exp.larger:.2f}": verdict(mean_gap, exp.larger),
            }
        ]
    )

    summary.to_csv("step6_no_rxx_paired_comparison.csv", index=False)
    print(summary.round(4).T.to_string(header=False))


if __name__ == "__main__":
    launch(__file__, main)
