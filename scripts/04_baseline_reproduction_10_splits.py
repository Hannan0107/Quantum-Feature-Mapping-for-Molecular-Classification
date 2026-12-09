"""Command-line version of notebooks/04_baseline_reproduction_10_splits.ipynb."""

from _experiment import launch


def main(exp):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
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
    from sklearn.preprocessing import StandardScaler

    # --- CONFIGURATION ---

    OUTPUT_FILE = exp.run["output_files"][0]
    ALPHA = exp.circuit["alpha"]
    N_QUBITS = exp.circuit["n_qubits"]
    SHOTS = exp.shots
    SEED = exp.seeds["aer"]
    PAPER_ACCURACY = exp.settings["paper_simulator_accuracy"]
    EN_MAP = exp.circuit["electronegativity"]

    def qmse_hero_normal(smiles):
        """Build the paper's 12-qubit circuit for one molecule."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES in the fixed dataset: {smiles}")

        atoms = list(mol.GetAtoms())
        qc = QuantumCircuit(N_QUBITS)

        # The first 10 atoms each get their own qubit.
        backbone = atoms[:10]
        tail = atoms[10:]
        mol_to_qubit = {atom.GetIdx(): i for i, atom in enumerate(backbone)}

        for atom in backbone:
            en = EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            qc.ry(ALPHA * en**2, mol_to_qubit[atom.GetIdx()])

        # Split the remaining atoms between the two summary qubits.
        tail_A = tail[0::2]
        tail_B = tail[1::2]

        if tail_A:
            total_en_A = sum(
                EN_MAP.get(a.GetSymbol(), exp.circuit["unknown_element_fallback"]) for a in tail_A
            )
            qc.ry((ALPHA / 2) * total_en_A, 10)

        if tail_B:
            total_en_B = sum(
                EN_MAP.get(a.GetSymbol(), exp.circuit["unknown_element_fallback"]) for a in tail_B
            )
            qc.ry((ALPHA / 2) * total_en_B, 11)

        # Apply the bond operations from the public code.
        for bond in mol.GetBonds():
            q1 = mol_to_qubit.get(bond.GetBeginAtomIdx())
            q2 = mol_to_qubit.get(bond.GetEndAtomIdx())
            phi = bond.GetBondTypeAsDouble() / 2

            if q1 is not None and q2 is not None:
                qc.rxx(phi, q1, q2)
            elif q1 is not None:
                qc.rxx(phi, q1, 10)
                qc.rxx(phi, q1, 11)
            elif q2 is not None:
                qc.rxx(phi, q2, 10)
                qc.rxx(phi, q2, 11)

        qc.measure_all()
        return qc

    def extract_features(pub_result):
        """Convert measurement counts into 4,096 outcome frequencies."""
        counts = pub_result.data.meas.get_counts()
        total_shots = sum(counts.values())
        features = np.zeros(2**N_QUBITS)

        for bit_string, count in counts.items():
            position = int(bit_string, 2)
            features[position] = count / total_shots

        return features

    def calculate_metrics(y_true, predictions, positive_probabilities):
        """Calculate all five metrics for one model on one test split."""
        return {
            "Accuracy": accuracy_score(y_true, predictions),
            "Precision": precision_score(y_true, predictions, zero_division=0),
            "Recall": recall_score(y_true, predictions, zero_division=0),
            "F1-Score": f1_score(y_true, predictions, zero_division=0),
            "AUC-ROC": roc_auc_score(y_true, positive_probabilities),
        }

    # --- 1. LOAD THE FIXED DATASET AND SAVED SPLITS ---

    # Keep the rows in the order used when the split file was created.
    df_final = exp.df
    y = df_final["p_np"].to_numpy()
    smiles_list = df_final["smiles"].to_numpy()
    saved_splits = exp.folds

    print(f"Loaded {len(df_final)} molecules and {len(saved_splits)} splits.")

    # --- 2. GENERATE FEATURES ONCE FOR ALL MOLECULES ---

    # A. Quantum simulator features
    print("Running the quantum simulator...", flush=True)

    circuits = [qmse_hero_normal(smiles) for smiles in smiles_list]
    aer_sampler = AerSampler(seed=SEED)
    job = aer_sampler.run([(circuit,) for circuit in circuits], shots=SHOTS)

    X_sim = np.array([extract_features(result) for result in job.result()])

    # B. Classical features: 256-bit Morgan fingerprints, radius 2
    X_class = exp.morgan(smiles_list)

    print("Simulator feature shape:", X_sim.shape)
    print("Classical feature shape:", X_class.shape)

    # --- 3. TRAIN AND TEST ON EACH SAVED SPLIT ---

    results_list = []

    for i, split_data in enumerate(saved_splits):
        train_idx = np.array(split_data["train_idx"], dtype=int)
        test_idx = np.array(split_data["test_idx"], dtype=int)

        print(
            f"Split {i + 1} of {len(saved_splits)}: "
            f"{len(train_idx)} training, {len(test_idx)} testing",
            flush=True,
        )

        y_train = y[train_idx]
        y_test = y[test_idx]

        # A. Classical random forest
        forest = exp.forest()
        forest.fit(X_class[train_idx], y_train)

        rf_predictions = forest.predict(X_class[test_idx])
        rf_probabilities = forest.predict_proba(X_class[test_idx])[:, 1]

        rf_row = {"Split": i, "Method": "Classical (RF)"}
        rf_row.update(calculate_metrics(y_test, rf_predictions, rf_probabilities))
        results_list.append(rf_row)

        # B. Simulator SVM: fit the scaler using the outer training rows.
        scaler = StandardScaler()
        X_sim_train = scaler.fit_transform(X_sim[train_idx])
        X_sim_test = scaler.transform(X_sim[test_idx])

        # Step 2 uses the paper's fixed C=10.
        svm = exp.svm()
        svm.fit(X_sim_train, y_train)

        svm_predictions = svm.predict(X_sim_test)
        svm_probabilities = svm.predict_proba(X_sim_test)[:, 1]

        svm_row = {"Split": i, "Method": "Quantum Simulator"}
        svm_row.update(calculate_metrics(y_test, svm_predictions, svm_probabilities))
        results_list.append(svm_row)

    # SAVE AND DISPLAY ALL TEST RESULTS ---

    results_df = pd.DataFrame(results_list)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(results_df)} rows to {OUTPUT_FILE}")
    print("\nTest results for each split:")
    print(results_df.round(4).to_string(index=False))

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

    print(f"\nMean ± standard deviation across {len(saved_splits)} test splits:")
    for method, rows in results_df.groupby("Method", sort=False):
        print(f"\n{method}")
        for metric in metrics:
            print(f"  {metric:10s} {rows[metric].mean():.4f} ± {rows[metric].std():.4f}")

    if exp.archive:
        # COMPARE THE SIMULATOR RESULT WITH THE PAPER ---

        sim_accuracy = results_df.loc[results_df["Method"] == "Quantum Simulator", "Accuracy"]
        mean_accuracy = sim_accuracy.mean()
        gap_in_points = (mean_accuracy - PAPER_ACCURACY) * 100
        matches_at_two_decimals = f"{mean_accuracy:.2f}" == f"{PAPER_ACCURACY:.2f}"

        print("\nStep 2 baseline comparison")
        print(f"mean test accuracy: {mean_accuracy:.4f}")
        print(f"Paper's reported simulator accuracy: {PAPER_ACCURACY:.2f}")
        print(f"Difference: {gap_in_points:+.2f} percentage points")
        print(f"Match at the paper's two-decimal precision: {matches_at_two_decimals}")

    # --- 6. PLOT THE TEST ACCURACIES ---

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    sns.histplot(
        data=results_df,
        x="Accuracy",
        hue="Method",
        element="step",
        palette={"Classical (RF)": "#7f7f7f", "Quantum Simulator": "#2e2eff"},
        alpha=0.3,
    )
    plt.title(f"Test accuracy across {len(saved_splits)} saved splits")
    plt.xlabel("Test accuracy")
    plt.ylabel("Number of splits")
    plt.tight_layout()
    plt.savefig(f"baseline_histogram_{len(saved_splits)}_splits.png", dpi=180)
    plt.close()

    from matplotlib.ticker import PercentFormatter

    # Read the results produced by your experiment.
    results = pd.read_csv("baseline_test_metrics_10_splits.csv")

    # Each row is a split. Each column is a model's actual test accuracy.
    scores = results.pivot(index="Split", columns="Method", values="Accuracy")
    scores = scores.sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))

    # Draw one line per model using its scores from the CSV.
    for model_name in scores.columns:
        accuracy = scores[model_name]
        ax.plot(
            scores.index, accuracy, marker="o", label=f"{model_name} (mean {accuracy.mean():.1%})"
        )

    ax.set_title(f"Test accuracy across {len(scores)} saved splits")
    ax.set_xlabel("Split number")
    ax.set_ylabel("Test accuracy")
    ax.set_xticks(scores.index)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig("baseline_accuracy_by_split.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    launch(__file__, main)
