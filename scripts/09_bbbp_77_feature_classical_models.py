"""Command-line version of notebooks/09_bbbp_77_feature_classical_models.ipynb."""

from _experiment import launch


def main(exp):
    import numpy as np
    import pandas as pd
    from qiskit import QuantumCircuit
    from rdkit import Chem

    FEATURE_FILE = exp.run["output_files"][0]
    ALPHA = exp.circuit["alpha"]
    EN_MAP = exp.circuit["electronegativity"]

    def build_circuit(mol):
        atoms = list(mol.GetAtoms())
        circuit = QuantumCircuit(12)

        # Map the first 10 atoms to qubits 0 through 9.
        backbone = {atom.GetIdx(): i for i, atom in enumerate(atoms[:10])}

        for atom in atoms[:10]:
            en = EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            circuit.ry(ALPHA * en**2, backbone[atom.GetIdx()])

        # Encode the remaining atoms on summary qubits 10 and 11.
        tail = atoms[10:]
        for group, qubit in [(tail[0::2], 10), (tail[1::2], 11)]:
            if group:
                en_sum = sum(
                    EN_MAP.get(a.GetSymbol(), exp.circuit["unknown_element_fallback"])
                    for a in group
                )
                circuit.ry((ALPHA / 2) * en_sum, qubit)

        # Encode bonds using the original circuit's rules.
        for bond in mol.GetBonds():
            q1 = backbone.get(bond.GetBeginAtomIdx())
            q2 = backbone.get(bond.GetEndAtomIdx())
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

    # 2. Create the 77 column names. Every molecule starts with 77 zeros.
    empty_row = {}

    # 12 rotation columns
    for q in range(12):
        empty_row[f"rotation_{q}"] = 0.0

    # 45 possible pairs among qubits 0 through 9
    for q1 in range(10):
        for q2 in range(q1 + 1, 10):
            empty_row[f"bond_{q1}_{q2}"] = 0.0

    # 20 possible pairs from qubits 0–9 to summary qubits 10 and 11
    for q1 in range(10):
        for q2 in (10, 11):
            empty_row[f"bond_{q1}_{q2}"] = 0.0

    feature_columns = list(empty_row)
    assert len(feature_columns) == 77

    # 3. Read one molecule's actual gate angles into its 77 columns.
    def extract_features(circuit):
        row = empty_row.copy()

        for instruction in circuit.data:
            gate = instruction.operation

            if gate.name == "ry":
                q = circuit.find_bit(instruction.qubits[0]).index
                row[f"rotation_{q}"] += float(gate.params[0])

            elif gate.name == "rxx":
                # Sorting puts (3, 0) and (0, 3) in the same column.
                q1, q2 = sorted(circuit.find_bit(q).index for q in instruction.qubits)
                column = f"bond_{q1}_{q2}"

                if column not in row:
                    raise ValueError(f"Unexpected qubit pair: {column}")

                # If this pair appears twice, add both angles.
                row[column] += float(gate.params[0])

            elif gate.name not in ("barrier", "measure"):
                raise ValueError(f"Unexpected gate in the original circuit: {gate.name}")

        return row

    # 4. Read the fixed molecules in their original CSV order.
    source = exp.df

    rows = []

    for row_id, record in enumerate(source.itertuples(index=False)):
        mol = Chem.MolFromSmiles(record.smiles) if isinstance(record.smiles, str) else None
        if mol is None:
            raise ValueError(f"Invalid SMILES at source row {row_id}")

        # This circuit, SMILES, and label all belong to the same molecule.
        row = extract_features(build_circuit(mol))
        row["source_row"] = row_id
        row["smiles"] = record.smiles
        row["p_np"] = record.p_np
        rows.append(row)

    # 5. Save the dataset and show exactly what was captured.
    dataset = pd.DataFrame(rows)

    X_77 = dataset[feature_columns].to_numpy(dtype=float)
    y = dataset["p_np"].to_numpy()

    assert X_77.shape == (exp.n, 77)
    dataset.to_csv(FEATURE_FILE, index=False)

    print("Model input shape:", X_77.shape)
    print("Saved CSV shape:", dataset.shape)
    print("Saved:", FEATURE_FILE)

    print("\nFirst molecule:", dataset.loc[0, "smiles"])
    print("Known label:", y[0])
    print("Nonzero features for this molecule:")
    first = dataset.loc[0, feature_columns].astype(float)
    print(first[first != 0].to_string())

    from scipy.stats import t
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # 1. Load the 100 saved splits and their quantum reference accuracies.
    splits = exp.splits

    baseline = pd.read_csv(exp.input_paths["baseline_test_metrics_100_splits.csv"])
    reference = (
        baseline.loc[baseline["Method"] == "Quantum Simulator", ["Split", "Accuracy"]]
        .set_index("Split")
        .sort_index()
    )

    if reference.index.tolist() != list(range(len(exp.splits))):
        raise ValueError("Expected one quantum simulator accuracy per split ID 0–99.")

    quantum = reference["Accuracy"].to_numpy(dtype=float)
    if not np.isfinite(quantum).all() or np.any((quantum < 0) | (quantum > 1)):
        raise ValueError("Invalid quantum baseline accuracy.")

    print(f"Quantum simulator mean accuracy: {quantum.mean():.4f}")

    # 2. Train both classical models on the same 77 inputs.
    results = []

    for split_id, (train, test) in enumerate(splits):
        models = {
            "RBF SVM (77 features)": make_pipeline(
                StandardScaler(),
                exp.svm(),
            ),
            "Random Forest (77 features)": exp.forest(),
        }

        for method, model in models.items():
            # The SVM pipeline learns its scaling from these outer training rows.
            model.fit(X_77[train], y[train])

            predicted = model.predict(X_77[test])
            probability = model.predict_proba(X_77[test])[:, 1]
            truth = y[test]
            accuracy = accuracy_score(truth, predicted)

            results.append(
                {
                    "Split": split_id,
                    "Method": method,
                    "Accuracy": accuracy,
                    "Precision": precision_score(truth, predicted, zero_division=0),
                    "Recall": recall_score(truth, predicted, zero_division=0),
                    "F1-Score": f1_score(truth, predicted, zero_division=0),
                    "AUC-ROC": roc_auc_score(truth, probability),
                    "Quantum accuracy": quantum[split_id],
                    "Accuracy difference": accuracy - quantum[split_id],
                }
            )

    metrics = pd.DataFrame(results)
    metrics.to_csv("step5_test_metrics_100_splits.csv", index=False)

    scores = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    print("\nTest metrics across 100 splits:")
    print(metrics.groupby("Method")[scores].agg(["mean", "std"]).round(4).to_string())

    # 3. Apply the same decision rules as Step 4.
    def verdict(gap, margin):
        gap = round(float(gap), 12)

        if gap > margin:
            return "exceeds"
        if gap >= -margin:
            return "matches"
        if gap >= exp.settings["comparison"]["clearly_worse_below"]:
            return "inconclusive"
        return "clearly worse"

    comparisons = []

    for method, group in metrics.groupby("Method", sort=False):
        d = group["Accuracy difference"].to_numpy()
        gap = d.mean()
        sd = d.std(ddof=1)

        corrected_se = sd * np.sqrt(1 / len(d) + exp.n_test / exp.n_train)
        half_width = (
            t.ppf((1 + exp.settings["comparison"]["confidence_level"]) / 2, df=len(d) - 1)
            * corrected_se
        )

        comparisons.append(
            {
                "Method": method,
                "Mean accuracy": group["Accuracy"].mean(),
                "Mean AUC-ROC": group["AUC-ROC"].mean(),
                "Quantum mean accuracy": quantum.mean(),
                "Mean difference": gap,
                "SD of differences": sd,
                "Corrected SE": corrected_se,
                "95% lower": gap - half_width,
                "95% upper": gap + half_width,
                "Splits better than quantum": int(np.sum(d > 1e-12)),
                f"Verdict at {exp.smaller:.2f}": verdict(gap, exp.smaller),
                f"Primary verdict at {exp.primary:.2f}": verdict(gap, exp.primary),
                f"Verdict at {exp.larger:.2f}": verdict(gap, exp.larger),
            }
        )

    comparison = pd.DataFrame(comparisons)
    comparison.to_csv("step5_paired_comparison_100_splits.csv", index=False)

    print("\nPaired comparison:")
    print(comparison.round(4).to_string(index=False))
    print(f"Saved {len(metrics)} per-split results and {len(comparison)} comparisons.")


if __name__ == "__main__":
    launch(__file__, main)
