"""Command-line version of notebooks/12_atom_ordering_sensitivity.ipynb."""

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

    # 1. Configuration
    DATA = exp.data
    SPLITS = exp.split_file
    baseline_name = exp.settings["optional_baseline_accuracy_check"]
    BASELINE = exp.input_paths.get(baseline_name, exp.out / baseline_name)
    ORDER_SEEDS = exp.seeds["atom_order"]
    SIM_SEED = exp.seeds["aer"]
    SHOTS = exp.shots
    ALPHA = exp.circuit["alpha"]
    EN = exp.circuit["electronegativity"]
    df = exp.df
    y = df["p_np"].to_numpy()

    mols = []
    for i, smiles in enumerate(df["smiles"]):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid molecule at row {i}.")
        mols.append(mol)

    heavy = np.array([mol.GetNumHeavyAtoms() for mol in mols])
    print("Molecules with up to 10 heavy atoms:", np.sum(heavy <= 10))
    print("Molecules with over 10 heavy atoms:", np.sum(heavy > 10))

    # 3. Load and verify the same saved splits used by the baseline.
    splits = exp.splits

    def build_circuit(mol):
        atoms = list(mol.GetAtoms())
        qc = QuantumCircuit(12)
        backbone = {atom.GetIdx(): q for q, atom in enumerate(atoms[:10])}

        for atom in atoms[:10]:
            en = EN.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            qc.ry(ALPHA * en**2, backbone[atom.GetIdx()])

        tail = atoms[10:]
        for group, qubit in [(tail[0::2], 10), (tail[1::2], 11)]:
            if group:
                en_sum = sum(
                    EN.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
                    for atom in group
                )
                qc.ry((ALPHA / 2) * en_sum, qubit)

        for bond in mol.GetBonds():
            a = backbone.get(bond.GetBeginAtomIdx())
            b = backbone.get(bond.GetEndAtomIdx())
            angle = bond.GetBondTypeAsDouble() / 2

            if a is not None and b is not None:
                qc.rxx(angle, a, b)
            elif a is not None or b is not None:
                q = a if a is not None else b
                qc.rxx(angle, q, 10)
                qc.rxx(angle, q, 11)

        qc.measure_all()
        return qc

    # 5. Build and simulate one complete ordering of the dataset.
    def simulate_order(order_seed):
        circuits = []

        for row_id, mol in enumerate(mols):
            if order_seed is not None:
                # Combining seed and row ID gives this molecule its own shuffle.
                rng = np.random.default_rng([order_seed, row_id])
                permutation = rng.permutation(mol.GetNumAtoms()).tolist()
                mol = Chem.RenumberAtoms(mol, permutation)

            # With order_seed=None, this uses the original molecule unchanged.
            circuits.append(build_circuit(mol))

        sampler = AerSampler(seed=SIM_SEED)
        outputs = sampler.run([(c,) for c in circuits], shots=SHOTS).result()

        if len(outputs) != len(mols):
            raise ValueError("Expected one simulator result per molecule.")

        X = np.zeros((len(mols), 2**12))

        for row_id, output in enumerate(outputs):
            counts = output.data.meas.get_counts()
            if sum(counts.values()) != SHOTS:
                raise ValueError(f"Unexpected shot count at row {row_id}.")

            for bitstring, count in counts.items():
                X[row_id, int(bitstring, 2)] = count / SHOTS

        return X

    # 6. Simulate once per ordering, then reuse its features across 100 splits.
    prediction_blocks = []

    for order_seed in [None] + ORDER_SEEDS:
        order = "original" if order_seed is None else f"shuffle_{order_seed}"
        print(f"Running {order} ...", flush=True)

        X = simulate_order(order_seed)

        for split_id, (train, test) in enumerate(splits):
            model = make_pipeline(
                StandardScaler(),
                exp.svm(),
            )

            # Train on all outer training molecules in this split.
            model.fit(X[train], y[train])

            # Keep individual predictions so we can compare identical test rows.
            prediction_blocks.append(
                pd.DataFrame(
                    {
                        "Order": order,
                        "Split": split_id,
                        "source_row": test,
                        "heavy_atoms": heavy[test],
                        "label": y[test],
                        "prediction": model.predict(X[test]),
                        "probability": model.predict_proba(X[test])[:, 1],
                    }
                )
            )

    pred = pd.concat(prediction_blocks, ignore_index=True)
    pred.to_csv("step8_predictions.csv", index=False)

    print("Saved test predictions:", len(pred))  # 6 orders × 100 splits × 50 = 30,000

    # Compare the two definitions on the same dataset rows.
    atom_counts = np.array([mol.GetNumAtoms() for mol in mols])
    print("Rows with at most 10 heavy atoms:", np.sum(heavy <= 10))
    print("Rows with no encoded tail:", np.sum(atom_counts <= 10))
    print(
        "Rows in the small-heavy-atom group that still have a tail:",
        np.sum((heavy <= 10) & (atom_counts > 10)),
    )

    def rotation_angles(mol):
        """Read the 12 RY angles from the actual circuit."""
        circuit = build_circuit(mol)
        angles = np.zeros(12)
        for instruction in circuit.data:
            if instruction.operation.name == "ry":
                q = circuit.find_bit(instruction.qubits[0]).index
                angles[q] += float(instruction.operation.params[0])
        return angles

    original_angles = [rotation_angles(mol) for mol in mols]
    checks = []

    for seed in ORDER_SEEDS:
        changed_order = 0
        changed_backbone = 0
        changed_tail_molecule_angles = 0

        for row_id, mol in enumerate(mols):
            # Tag each atom so even two carbon atoms can be told apart.
            tagged = Chem.Mol(mol)
            for atom in tagged.GetAtoms():
                atom.SetIntProp("_original_atom_id", atom.GetIdx())

            n = tagged.GetNumAtoms()
            rng = np.random.default_rng([seed, row_id])
            order = rng.permutation(n).tolist()
            shuffled = Chem.RenumberAtoms(tagged, order)

            # Did RDKit put the requested original atoms in the requested positions?
            observed = [a.GetIntProp("_original_atom_id") for a in shuffled.GetAtoms()]
            assert observed == order, f"Wrong permutation at seed {seed}, row {row_id}"

            changed_order += int(order != list(range(n)))
            new_angles = rotation_angles(shuffled)

            if n <= 10:
                # Stronger than checking the sorted angles: each angle must move
                # to the particular qubit requested by this permutation.
                expected = original_angles[row_id][order]
                assert np.allclose(new_angles[:n], expected), (
                    f"No-tail rotation mismatch at seed {seed}, row {row_id}"
                )
            else:
                changed_backbone += int(set(order[:10]) != set(range(10)))
                changed_tail_molecule_angles += int(
                    not np.allclose(new_angles, original_angles[row_id])
                )

        checks.append(
            {
                "Seed": seed,
                "Rows with changed atom order": changed_order,
                "Rows with a tail": int(np.sum(atom_counts > 10)),
                "Tail rows with different atoms in first 10": changed_backbone,
                "Tail rows with changed RY vector": changed_tail_molecule_angles,
            }
        )

    shuffle_checks = pd.DataFrame(checks)
    print(shuffle_checks.to_string(index=False))
    shuffle_checks.to_csv("step8_shuffle_checks.csv", index=False)

    # 7. Score each ordering, split, and size group.
    score_rows = []

    for (order, split_id), block in pred.groupby(["Order", "Split"], sort=False):
        groups = {
            "All": block,
            "Up to 10": block[block["heavy_atoms"] <= 10],
            "Over 10": block[block["heavy_atoms"] > 10],
        }

        for group, part in groups.items():
            row = {
                "Order": order,
                "Split": split_id,
                "Group": group,
                "n_test": len(part),
            }

            if len(part):
                truth = part["label"]
                guess = part["prediction"]

                row.update(
                    {
                        "Accuracy": accuracy_score(truth, guess),
                        "Precision": precision_score(truth, guess, zero_division=0),
                        "Recall": recall_score(truth, guess, zero_division=0),
                        "F1": f1_score(truth, guess, zero_division=0),
                        "AUC": (
                            roc_auc_score(truth, part["probability"])
                            if truth.nunique() == 2
                            else np.nan
                        ),
                    }
                )

            score_rows.append(row)

    scores = pd.DataFrame(score_rows)
    scores.to_csv("step8_split_metrics.csv", index=False)

    # 8. Pair each shuffled score with the ORIGINAL score for that split AND group.
    original = scores[scores["Order"] == "original"]
    reference = original[["Split", "Group", "Accuracy"]].rename(columns={"Accuracy": "Original"})

    paired = scores[scores["Order"] != "original"].merge(
        reference, on=["Split", "Group"], validate="many_to_one"
    )
    paired["Gap"] = paired["Accuracy"] - paired["Original"]
    paired.to_csv("step8_paired_results.csv", index=False)

    by_seed = paired.groupby(["Order", "Group"], sort=False).agg(
        original_accuracy=("Original", "mean"),
        shuffled_accuracy=("Accuracy", "mean"),
        gap=("Gap", "mean"),
        shuffled_auc=("AUC", "mean"),
        scored_splits=("Accuracy", "count"),
        splits_with_auc=("AUC", "count"),
    )

    by_seed.to_csv("step8_by_seed_and_size.csv")
    print("\nAccuracy by ordering seed and heavy-atom group:")
    print(by_seed.round(4).to_string())

    # 9. Overall verdict using your existing decision rules.
    # Average the five orderings WITHIN each split first.
    # This gives 100 paired differences for the corrected interval.
    overall = paired[paired["Group"] == "All"]
    d = overall.groupby("Split")["Gap"].mean().to_numpy()

    se = d.std(ddof=1) * np.sqrt(1 / len(d) + exp.n_test / exp.n_train)
    half_width = t.ppf((1 + exp.settings["comparison"]["confidence_level"]) / 2, df=len(d) - 1) * se
    gap = round(float(d.mean()), 12)

    def verdict(gap, margin):
        if gap > margin:
            return "exceeds"
        if gap >= -margin:
            return "matches"
        if gap >= exp.settings["comparison"]["clearly_worse_below"]:
            return "inconclusive"
        return "clearly worse"

    summary = pd.DataFrame(
        [
            {
                "Original accuracy": overall["Original"].mean(),
                "Shuffled accuracy": overall["Accuracy"].mean(),
                "Mean paired gap": gap,
                "Corrected SE": se,
                "95% lower": gap - half_width,
                "95% upper": gap + half_width,
                "Splits better after averaging seeds": int(np.sum(d > 1e-12)),
                f"Verdict at {exp.smaller:.2f}": verdict(gap, exp.smaller),
                f"Primary verdict at {exp.primary:.2f}": verdict(gap, exp.primary),
                f"Verdict at {exp.larger:.2f}": verdict(gap, exp.larger),
            }
        ]
    )

    summary.to_csv("step8_summary.csv", index=False)
    print("\nOverall paired comparison:")
    print(summary.T.to_string(header=False))

    # 10. Check the original-order rerun against the archived baseline, if available.
    if BASELINE.is_file():
        historic = pd.read_csv(BASELINE)
        historic = historic[historic["Method"] == "Quantum Simulator"].sort_values("Split")

        if historic["Split"].tolist() != list(range(len(exp.splits))):
            raise ValueError("Expected one archived simulator result per split.")

        current = original[original["Group"] == "All"].sort_values("Split")
        matches = np.isclose(
            current["Accuracy"].to_numpy(),
            historic["Accuracy"].to_numpy(),
            atol=1e-12,
            rtol=0,
        )

        print(
            f"\nOriginal rerun matches archived accuracy on {matches.sum()}/{len(exp.splits)} splits."
        )
        if not matches.all():
            print(
                "The paired results use this run's original ordering. "
                "Check the archived run's inputs, package versions, and seeds "
                "before treating the rerun as an exact reproduction."
            )

    # 11. Save the settings and input file hashes.
    input_paths = [DATA, SPLITS] + ([BASELINE] if BASELINE.is_file() else [])

    config = {
        "order_seeds": ORDER_SEEDS,
        "permutation_rng": "default_rng([order_seed, source_row])",
        "simulator_seed": SIM_SEED,
        "shots": SHOTS,
        "qubits": 12,
        "alpha": ALPHA,
        "electronegativity": EN,
        "fallback_electronegativity": exp.circuit["unknown_element_fallback"],
        "backbone_atoms": 10,
        "svm": exp.settings["svm"],
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},
        "versions": {
            pkg: version(pkg)
            for pkg in ["numpy", "pandas", "rdkit", "qiskit", "qiskit-aer", "scikit-learn", "scipy"]
        },
    }
    Path("step8_config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    launch(__file__, main)
