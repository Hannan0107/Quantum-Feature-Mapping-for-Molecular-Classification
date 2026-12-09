"""Command-line version of notebooks/03_svm_rf_validation.ipynb."""

from _experiment import launch


def main(exp):
    import numpy as np
    import pandas as pd

    # Qiskit Imports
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
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.preprocessing import StandardScaler

    EN_MAP = exp.circuit["electronegativity"]
    ALPHA = exp.circuit["alpha"]
    SHOTS = exp.shots

    def qmse_hero_normal(smiles):

        n_qubits = 12
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        atoms = [a for a in mol.GetAtoms()]
        qc = QuantumCircuit(n_qubits)

        # --- 1. BACKBONE ENCODING (Exact Atomic Mapping) ---
        # θᵢ = α · χᵢ²  for i ∈ {0, …, 9}
        n_exact = 10
        backbone = atoms[:n_exact]
        tail = atoms[n_exact:]
        mol_to_qubit = {atom.GetIdx(): i for i, atom in enumerate(backbone)}

        for atom in backbone:
            en = EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            qc.ry(ALPHA * (en**2), mol_to_qubit[atom.GetIdx()])

        # --- 2. TAIL SUMMARY ENCODING (Alternating Dimensional Compression) ---
        # θ₁₀ = (α/2) · Σχₐ   (set A: even-indexed tail atoms)
        # θ₁₁ = (α/2) · Σχᵦ   (set B: odd-indexed tail atoms)
        if tail:
            tail_A = tail[0::2]
            tail_B = tail[1::2]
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

        # --- 3. TOPOLOGICAL ENTANGLEMENT (Bond Architecture) ---
        # ϕᵢⱼ = wᵢⱼ / 2  applied uniformly to ALL bond cases
        for bond in mol.GetBonds():
            idx1, idx2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            q1, q2 = mol_to_qubit.get(idx1), mol_to_qubit.get(idx2)

            b_type = bond.GetBondTypeAsDouble()
            phi_ij = b_type / 2

            if q1 is not None and q2 is not None:
                # Backbone ↔ backbone: direct entanglement
                qc.rxx(phi_ij, q1, q2)
            elif q1 is not None:
                # Backbone → tail: symmetrically distributed to both summary qubits
                qc.rxx(phi_ij, q1, 10)
                qc.rxx(phi_ij, q1, 11)
            elif q2 is not None:
                # Tail → backbone: symmetrically distributed to both summary qubits
                qc.rxx(phi_ij, q2, 10)
                qc.rxx(phi_ij, q2, 11)

        qc.measure_all()
        return qc

    def extract_features(pub_result, n_qubits=12):
        counts = pub_result.data.meas.get_counts()
        p = np.zeros(2**n_qubits)
        tot = sum(counts.values())
        for k, v in counts.items():
            idx = int(k, 2) if isinstance(k, str) else k
            if idx < len(p):
                p[idx] = v / tot
        return p

    # --- 1. DATA PREPARATION ---

    df_final = exp.df
    saved_splits = exp.folds

    y = df_final["p_np"].values
    smiles_list = df_final["smiles"].values
    circuits = [qmse_hero_normal(s) for s in smiles_list]

    # --- 3. FEATURE EXTRACTION ---

    # A. Simulator
    print("Running Simulator...")
    aer_sampler = AerSampler(seed=exp.seeds["aer"])
    X_sim = np.array(
        [
            extract_features(p)
            for p in aer_sampler.run([(c,) for c in circuits], shots=SHOTS).result()
        ]
    )

    # C. Classical (256-bit radius-2 Morgan fingerprints / ECFP4)
    X_class = exp.morgan(smiles_list)

    # --- 4. VALIDATION ON THE SAVED TRAINING ROWS ---

    results_list = []

    # Both models use the same five metrics.
    def calculate_metrics(y_true, predictions, probabilities):
        return {
            "Accuracy": accuracy_score(y_true, predictions),
            "Precision": precision_score(y_true, predictions, zero_division=0),
            "Recall": recall_score(y_true, predictions, zero_division=0),
            "F1-Score": f1_score(y_true, predictions, zero_division=0),
            "AUC-ROC": roc_auc_score(y_true, probabilities),
        }

    for i, split_data in enumerate(saved_splits):
        # Read this round's training row numbers from the JSON.
        print(f"Starting split {i + 1} of {len(saved_splits)}", flush=True)
        train_idx = np.array(split_data["train_idx"], dtype=int)

        # Divide the training rows into fitting and validation subsets.
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=exp.settings["inner_split"]["test_size"],
            random_state=exp.seeds["inner_split"],
        )
        fit_positions, val_positions = next(splitter.split(train_idx, y[train_idx]))

        # Convert positions within the training set back to row numbers in the CSV.
        fit_idx = train_idx[fit_positions]
        val_idx = train_idx[val_positions]

        y_fit = y[fit_idx]
        y_val = y[val_idx]

        # A. Classical random forest: one result per round.
        clf_c = exp.forest()
        clf_c.fit(X_class[fit_idx], y_fit)

        y_pred_c = clf_c.predict(X_class[val_idx])
        y_prob_c = clf_c.predict_proba(X_class[val_idx])[:, 1]

        row = {"Split": i, "Method": "Classical (RF)", "C": None}
        row.update(calculate_metrics(y_val, y_pred_c, y_prob_c))
        results_list.append(row)

        # B. Simulator SVM: prepare the same inner split for every C.
        scaler = StandardScaler()
        X_fit_scaled = scaler.fit_transform(X_sim[fit_idx])
        X_val_scaled = scaler.transform(X_sim[val_idx])

        for C in exp.settings["svm_C_candidates"]:
            clf_s = exp.svm(C=C)
            clf_s.fit(X_fit_scaled, y_fit)

            y_pred_s = clf_s.predict(X_val_scaled)
            y_prob_s = clf_s.predict_proba(X_val_scaled)[:, 1]

            row = {"Split": i, "Method": "Quantum Simulator", "C": C}
            row.update(calculate_metrics(y_val, y_pred_s, y_prob_s))
            results_list.append(row)

    # Collect the results from all rounds.
    results_df = pd.DataFrame(results_list)
    results_df["C"] = results_df["C"].astype("Int64")

    # Save the full results.
    filename = exp.run["output_files"][0]
    results_df.to_csv(filename, index=False)
    print(f"Saved {len(results_df)} rows to {filename}")

    # Display every split, with all five metrics visible.
    columns = ["Method", "C", "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

    for split_number, round_results in results_df.groupby("Split", sort=True):
        print(f"\nSplit {split_number} — validation results")
        print(round_results[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    launch(__file__, main)
