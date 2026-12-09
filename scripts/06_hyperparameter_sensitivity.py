"""Command-line version of notebooks/06_hyperparameter_sensitivity.ipynb."""

from _experiment import launch


def main(exp):
    # This reproduces the exploratory notebook. Its pooled selection can use
    # rows held out by another split. Keep these scores out of the primary table.
    from itertools import product

    import numpy as np
    import pandas as pd
    from qiskit import QuantumCircuit
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    from rdkit import Chem
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.preprocessing import StandardScaler

    EN_MAP = exp.circuit["electronegativity"]
    ALPHA = exp.circuit["alpha"]
    N_QUBITS = exp.circuit["n_qubits"]
    SHOTS = exp.shots
    SEED = exp.seeds["forest"]
    PUBLISHED_C = exp.settings["svm_outer"]["C"]
    SVM_C_GRID = exp.settings["svm_C_candidates"]
    grid = exp.settings["forest_grid"]
    RF_GRID = [dict(zip(grid, values)) for values in product(*grid.values())]
    RF_CURRENT = {"n_estimators": exp.settings["forest_baseline"]["n_estimators"]}
    INNER_TEST_SIZE = exp.settings["inner_split"]["test_size"]
    INNER_SEED = exp.seeds["inner_split"]

    def build_circuit(smiles):
        """The 10+2 feature map: 10 backbone qubits, 2 tail summary qubits."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES in the fixed dataset: {smiles}")

        atoms = list(mol.GetAtoms())
        qc = QuantumCircuit(N_QUBITS)

        backbone, tail = atoms[:10], atoms[10:]
        mol_to_qubit = {atom.GetIdx(): i for i, atom in enumerate(backbone)}

        for atom in backbone:
            en = EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            qc.ry(ALPHA * en**2, mol_to_qubit[atom.GetIdx()])

        if tail:
            tail_A, tail_B = tail[0::2], tail[1::2]
            if tail_A:
                qc.ry(
                    (ALPHA / 2)
                    * sum(
                        EN_MAP.get(a.GetSymbol(), exp.circuit["unknown_element_fallback"])
                        for a in tail_A
                    ),
                    10,
                )
            if tail_B:
                qc.ry(
                    (ALPHA / 2)
                    * sum(
                        EN_MAP.get(a.GetSymbol(), exp.circuit["unknown_element_fallback"])
                        for a in tail_B
                    ),
                    11,
                )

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
        """Measurement counts to 4,096 outcome frequencies."""
        counts = pub_result.data.meas.get_counts()
        total = sum(counts.values())
        features = np.zeros(2**N_QUBITS)
        for bit_string, count in counts.items():
            features[int(bit_string, 2)] = count / total
        return features

    def rf_label(params):
        """Readable, stable label for one forest configuration."""
        return (
            f"n_estimators={params.get('n_estimators', 100)},"
            f"max_features={params.get('max_features', 'sqrt')},"
            f"min_samples_leaf={params.get('min_samples_leaf', 1)}"
        )

    def nadeau_bengio_se(differences, test_fraction=0.2):
        """
        Corrected standard error for repeated train/test resampling
        (Nadeau and Bengio, 2003). The splits reuse the same molecules, so the
        naive sd/sqrt(n) understates the true uncertainty.
        """
        n = len(differences)
        ratio = test_fraction / (1 - test_fraction)
        return differences.std(ddof=1) * np.sqrt(1 / n + ratio)

    df = exp.df
    y = df["p_np"].to_numpy()
    smiles_list = df["smiles"].to_numpy()
    saved_splits = exp.folds
    # 2. Features, computed once per molecule.
    print("Running the quantum simulator...", flush=True)
    circuits = [build_circuit(s) for s in smiles_list]
    job = AerSampler(seed=exp.seeds["aer"]).run([(c,) for c in circuits], shots=SHOTS)
    X_sim = np.array([extract_features(r) for r in job.result()])

    X_class = exp.morgan(smiles_list)
    print(f"Simulator features {X_sim.shape}, classical features {X_class.shape}")

    # 3. Inner validation folds, carved from the training rows only.
    inner_folds = []
    for split_data in saved_splits:
        train_idx = np.array(split_data["train_idx"], dtype=int)
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=INNER_TEST_SIZE, random_state=INNER_SEED
        )
        fit_pos, val_pos = next(splitter.split(train_idx, y[train_idx]))
        inner_folds.append((train_idx[fit_pos], train_idx[val_pos]))

    n_fit, n_val = len(inner_folds[0][0]), len(inner_folds[0][1])
    print(f"Inner validation: {n_fit} fitting rows, {n_val} validation rows per split\n")

    # 4. Candidate search on the inner folds.
    inner_rows = []

    print("Random Forest candidates (mean inner-fold validation accuracy):")
    for params in RF_GRID + [RF_CURRENT]:
        scores = []
        for fit_idx, val_idx in inner_folds:
            model = RandomForestClassifier(random_state=SEED, **params)
            model.fit(X_class[fit_idx], y[fit_idx])
            scores.append(accuracy_score(y[val_idx], model.predict(X_class[val_idx])))
        label = rf_label(params)
        is_current = params is RF_CURRENT
        for i, score in enumerate(scores):
            inner_rows.append(
                {
                    "Model": "Classical (RF)",
                    "Params": label,
                    "Split": i,
                    "ValidationAccuracy": score,
                }
            )
        marker = "   <- current notebook setting" if is_current else ""
        print(f"  {np.mean(scores):.4f}   {label}{marker}")

    print("\nQuantum SVM candidates (mean inner-fold validation accuracy):")
    for C in SVM_C_GRID:
        scores = []
        for fit_idx, val_idx in inner_folds:
            scaler = StandardScaler()
            X_fit = scaler.fit_transform(X_sim[fit_idx])
            X_val = scaler.transform(X_sim[val_idx])
            model = exp.svm(C=C, probability=exp.settings["svm_inner_probability"])
            model.fit(X_fit, y[fit_idx])
            scores.append(accuracy_score(y[val_idx], model.predict(X_val)))
        label = f"C={C}"
        for i, score in enumerate(scores):
            inner_rows.append(
                {
                    "Model": "Quantum Simulator",
                    "Params": label,
                    "Split": i,
                    "ValidationAccuracy": score,
                }
            )
        marker = "   <- published setting" if C == PUBLISHED_C else ""
        print(f"  {np.mean(scores):.4f}   {label}{marker}")

    inner_df = pd.DataFrame(inner_rows)
    inner_path = "hyperparam_inner_validation.csv"
    inner_df.to_csv(inner_path, index=False)

    means = inner_df.groupby(["Model", "Params"])["ValidationAccuracy"].mean()

    rf_candidates = means["Classical (RF)"].drop(rf_label(RF_CURRENT))
    best_rf_label = rf_candidates.idxmax()
    best_rf = next(p for p in RF_GRID if rf_label(p) == best_rf_label)

    svm_means = means["Quantum Simulator"]
    best_C = int(svm_means.idxmax().split("=")[1])
    flat = svm_means[[f"C={c}" for c in SVM_C_GRID if c >= 2]]

    print(f"\nSelected forest configuration: {best_rf_label}")
    print(f"Best C: {best_C}; published C={PUBLISHED_C} scores {svm_means[f'C={PUBLISHED_C}']:.4f}")
    print(f"SVM validation spread across C=2..10: {flat.max() - flat.min():.4f}")

    # 5. Outer test folds. Hyperparameters are now frozen.
    print("\nEvaluating on the held-out test folds...", flush=True)

    def test_forest(params):
        scores = []
        for split_data in saved_splits:
            train_idx = np.array(split_data["train_idx"], dtype=int)
            test_idx = np.array(split_data["test_idx"], dtype=int)
            model = RandomForestClassifier(random_state=SEED, **params)
            model.fit(X_class[train_idx], y[train_idx])
            scores.append(accuracy_score(y[test_idx], model.predict(X_class[test_idx])))
        return np.array(scores)

    def test_svm(C):
        scores = []
        for split_data in saved_splits:
            train_idx = np.array(split_data["train_idx"], dtype=int)
            test_idx = np.array(split_data["test_idx"], dtype=int)
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_sim[train_idx])
            X_test = scaler.transform(X_sim[test_idx])
            model = exp.svm(C=C)
            model.fit(X_train, y[train_idx])
            scores.append(accuracy_score(y[test_idx], model.predict(X_test)))
        return np.array(scores)

    rf_current_acc = test_forest(RF_CURRENT)
    rf_tuned_acc = test_forest(best_rf)
    quantum_acc = test_svm(PUBLISHED_C)

    outer_df = pd.DataFrame(
        {
            "Split": range(len(saved_splits)),
            "RF_current": rf_current_acc,
            "RF_tuned": rf_tuned_acc,
            "Quantum_SVM": quantum_acc,
        }
    )
    outer_path = "hyperparam_outer_test.csv"
    outer_df.to_csv(outer_path, index=False)

    # 6. Summary.
    print("\n" + "=" * 72)
    print("TEST ACCURACY")
    print("=" * 72)
    for name, scores in [
        (f"RF, current ({rf_label(RF_CURRENT)})", rf_current_acc),
        (f"RF, selected ({best_rf_label})", rf_tuned_acc),
        (f"Quantum SVM, C={PUBLISHED_C}", quantum_acc),
    ]:
        print(f"  {scores.mean():.4f} +/- {scores.std(ddof=1):.4f}   {name}")

    print(
        f"\n  Effect of tuning the forest: "
        f"{rf_tuned_acc.mean() - rf_current_acc.mean():+.4f} "
        f"({(rf_tuned_acc.mean() - rf_current_acc.mean()) * len(saved_splits[0]['test_idx']):+.2f} "
        f"of {len(saved_splits[0]['test_idx'])} test molecules per split)"
    )

    print("\n" + "=" * 72)
    print("PAIRED DIFFERENCE (quantum - classical), per split")
    print("=" * 72)
    for name, scores in [("RF current", rf_current_acc), ("RF selected", rf_tuned_acc)]:
        d = quantum_acc - scores
        se_nb = nadeau_bengio_se(d, exp.n_test / exp.n)
        print(
            f"  vs {name:12s} {d.mean():+.4f}   "
            f"sd {d.std(ddof=1):.4f}   "
            f"Nadeau-Bengio SE {se_nb:.4f}   "
            f"quantum wins {(d > 0).sum()}/{len(d)}"
        )

    print(f"\nWrote {inner_path}")
    print(f"Wrote {outer_path}")


if __name__ == "__main__":
    launch(__file__, main)
