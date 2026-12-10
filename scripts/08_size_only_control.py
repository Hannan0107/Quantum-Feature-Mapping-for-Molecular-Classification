"""Command-line version of notebooks/08_size_only_control.ipynb."""

from _experiment import launch


def main(exp):
    import numpy as np
    import pandas as pd
    from qiskit import QuantumCircuit, transpile
    from rdkit import Chem
    from scipy.stats import t
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import StandardScaler

    # ============================================================
    # 1. Configuration
    # ============================================================

    BASELINE_FILE = "baseline_test_metrics_100_splits.csv"
    METRICS_FILE, COMPARISON_FILE = exp.run["output_files"]
    N_TRAIN, N_TEST = exp.n_train, exp.n_test
    N_SPLITS = len(exp.folds)
    ALPHA = exp.circuit["alpha"]
    N_QUBITS = exp.circuit["n_qubits"]
    EN_MAP = exp.circuit["electronegativity"]
    transpiler = exp.settings["transpile"]
    BASIS_GATES = transpiler["basis_gates"]
    OPTIMIZATION_LEVEL = transpiler["optimization_level"]
    TRANSPILE_SEED = transpiler["seed_transpiler"]
    REFERENCE_METHOD = "Quantum Simulator"
    CLEARLY_WORSE_MARGIN = -exp.settings["comparison"]["clearly_worse_below"]
    df = exp.df
    y = df["p_np"].to_numpy()
    splits = exp.splits

    print(f"Loaded {len(df)} molecules and {len(splits)} verified splits.")

    # ============================================================
    # 3. Load the quantum simulator's test accuracy for each split
    # ============================================================

    baseline = pd.read_csv(exp.input_paths[BASELINE_FILE])

    reference_rows = baseline.loc[
        baseline["Method"] == REFERENCE_METHOD, ["Split", "Accuracy"]
    ].sort_values("Split")

    if reference_rows["Split"].tolist() != list(range(N_SPLITS)):
        raise ValueError("Expected one quantum test result for each split ID 0–99.")

    reference_accuracy = reference_rows["Accuracy"].to_numpy(dtype=float)

    if (
        not np.isfinite(reference_accuracy).all()
        or not ((reference_accuracy >= 0) & (reference_accuracy <= 1)).all()
    ):
        raise ValueError("Baseline accuracies must be numbers between 0 and 1.")

    print(f"Quantum simulator mean test accuracy: {reference_accuracy.mean():.4f}")

    # ============================================================
    # 4. Build the original circuit for one molecule
    # ============================================================

    def build_circuit(mol):
        atoms = list(mol.GetAtoms())
        circuit = QuantumCircuit(N_QUBITS)

        backbone = atoms[:10]
        tail = atoms[10:]
        atom_to_qubit = {atom.GetIdx(): i for i, atom in enumerate(backbone)}

        # First ten atoms: one rotation per atom.
        for atom in backbone:
            en = EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            circuit.ry(ALPHA * en**2, atom_to_qubit[atom.GetIdx()])

        # Remaining atoms: alternating groups on qubits 10 and 11.
        for group, qubit in [(tail[0::2], 10), (tail[1::2], 11)]:
            if group:
                en_sum = sum(
                    EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
                    for atom in group
                )
                circuit.ry((ALPHA / 2) * en_sum, qubit)

        # Apply the same bond gates as the original baseline circuit.
        for bond in mol.GetBonds():
            q1 = atom_to_qubit.get(bond.GetBeginAtomIdx())
            q2 = atom_to_qubit.get(bond.GetEndAtomIdx())
            angle = bond.GetBondTypeAsDouble() / 2

            if q1 is not None and q2 is not None:
                circuit.rxx(angle, q1, q2)
            elif q1 is not None:
                circuit.rxx(angle, q1, 10)
                circuit.rxx(angle, q1, 11)
            elif q2 is not None:
                circuit.rxx(angle, q2, 10)
                circuit.rxx(angle, q2, 11)

        circuit.measure_all()
        return circuit

    # ============================================================
    # 5. Calculate the two numbers for each molecule
    # ============================================================

    molecules = []
    for row_id, smiles in enumerate(df["smiles"]):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            raise ValueError(f"Invalid SMILES at molecule row {row_id}.")
        molecules.append(mol)

    # First number: heavy-atom count.
    heavy_atoms = np.array([mol.GetNumHeavyAtoms() for mol in molecules])

    # Second number: CZ count after compilation to the chosen gate set.
    # This uses no device coupling map and requires no circuit shots.
    print("Transpiling circuits to count CZ gates...")
    circuits = [build_circuit(mol) for mol in molecules]

    transpiled_circuits = transpile(
        circuits,
        basis_gates=BASIS_GATES,
        optimization_level=OPTIMIZATION_LEVEL,
        seed_transpiler=TRANSPILE_SEED,
        num_processes=1,
    )

    cz_gates = np.array([circuit.count_ops().get("cz", 0) for circuit in transpiled_circuits])

    if np.all(cz_gates == 0):
        raise ValueError("No CZ gates were found in any transpiled circuit.")

    # Display real examples from your data so you can see the two inputs and label.
    preview = pd.DataFrame(
        {
            "Heavy atoms": heavy_atoms,
            "CZ gates": cz_gates,
            "Known label": y,
        }
    )
    print("\nFirst five molecules:")
    print(preview.head().to_string(index=False))

    # ============================================================
    # 6. Define exactly what each model gets to see
    # ============================================================

    feature_sets = {
        "Size (heavy-atom count)": heavy_atoms.reshape(-1, 1),  # one input
        "Size (CZ-gate count)": cz_gates.reshape(-1, 1),  # one input
        "Size (both)": np.column_stack([heavy_atoms, cz_gates]),  # two inputs
    }

    # ============================================================
    # 7. Train and evaluate all three models on the same 100 splits
    # ============================================================

    results = []

    for method, X in feature_sets.items():
        print(f"\nTraining {method} on {N_SPLITS} splits...")

        for split_id, (train_idx, test_idx) in enumerate(splits):
            # Learn the scaling from the outer training molecules.
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])

            # During training, the model gets the inputs and the known labels.
            model = LogisticRegression(
                **{k: v for k, v in exp.settings["model"].items() if k != "class"}
            )
            model.fit(X_train, y[train_idx])

            # During prediction, the model gets only the inputs.
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            # Now compare the predictions with the known test labels.
            y_test = y[test_idx]
            results.append(
                {
                    "Split": split_id,
                    "Method": method,
                    "Accuracy": accuracy_score(y_test, predictions),
                    "Precision": precision_score(y_test, predictions, zero_division=0),
                    "Recall": recall_score(y_test, predictions, zero_division=0),
                    "F1-Score": f1_score(y_test, predictions, zero_division=0),
                    "AUC-ROC": roc_auc_score(y_test, probabilities),
                }
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(METRICS_FILE, index=False)

    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    summary = results_df.groupby("Method", sort=False)[metric_names].agg(["mean", "std"])

    print(f"\nSaved {len(results_df)} per-split results to {METRICS_FILE}")
    print("\nTest metrics across the saved splits:")
    print(summary.round(4).to_string())

    # ============================================================
    # 8. Apply your decision rules to the paired accuracy differences
    # ============================================================

    def verdict(mean_difference, match_margin):
        difference = round(float(mean_difference), 12)

        if difference > match_margin:
            return "exceeds"
        if difference >= -match_margin:
            return "matches"
        if difference >= -CLEARLY_WORSE_MARGIN:
            return "inconclusive"
        return "clearly worse"

    comparisons = []

    for method, rows in results_df.groupby("Method", sort=False):
        control_accuracy = rows.sort_values("Split")["Accuracy"].to_numpy()

        # Split 0 is compared with quantum split 0, split 1 with split 1, etc.
        differences = control_accuracy - reference_accuracy
        mean_diff = differences.mean()
        sd_diff = differences.std(ddof=1)

        # Nadeau–Bengio corrected standard error and approximate 95% interval.
        corrected_se = sd_diff * np.sqrt(1 / N_SPLITS + N_TEST / N_TRAIN)
        t_critical = t.ppf(
            (1 + exp.settings["comparison"]["confidence_level"]) / 2, df=N_SPLITS - 1
        )

        comparisons.append(
            {
                "Method": method,
                "Mean accuracy": control_accuracy.mean(),
                "Mean AUC-ROC": rows["AUC-ROC"].mean(),
                "Quantum mean accuracy": reference_accuracy.mean(),
                "Mean difference": mean_diff,
                "SD of differences": sd_diff,
                "Corrected SE": corrected_se,
                "95% lower": mean_diff - t_critical * corrected_se,
                "95% upper": mean_diff + t_critical * corrected_se,
                "Splits better than quantum": int(np.sum(differences > 0)),
                f"Verdict at {exp.smaller:.2f}": verdict(mean_diff, exp.smaller),
                f"Primary verdict at {exp.primary:.2f}": verdict(mean_diff, exp.primary),
                f"Verdict at {exp.larger:.2f}": verdict(mean_diff, exp.larger),
            }
        )

    comparison_df = pd.DataFrame(comparisons)
    comparison_df.to_csv(COMPARISON_FILE, index=False)

    print("\nPaired comparison against the quantum simulator:")
    print(comparison_df.round(4).to_string(index=False))
    print(f"\nSaved paired comparisons to {COMPARISON_FILE}")


if __name__ == "__main__":
    launch(__file__, main)
