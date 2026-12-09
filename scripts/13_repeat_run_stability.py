"""Command-line version of notebooks/13_repeat_run_stability.ipynb."""

from _experiment import launch


def main(exp):
    from itertools import combinations

    import numpy as np
    import pandas as pd
    from qiskit import QuantumCircuit
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    from rdkit import Chem
    from scipy.spatial.distance import cdist, pdist

    # 1. Experiment settings and the ten molecules from Table IV
    N_QUBITS = exp.circuit["n_qubits"]
    N_REPEATS = exp.settings["repeats"]
    SHOTS = exp.shots
    BASE_SEED = exp.seeds["aer_base"]
    ALPHA = exp.circuit["alpha"]
    DISTANCE = "euclidean"
    STABILITY_THRESHOLD = exp.settings["stability_ratio_at_least"]
    MOLECULES = {m["name"]: m["smiles"] for m in exp.settings["molecules_in_run_order"]}
    EN_MAP = exp.circuit["electronegativity"]

    def build_circuit(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        circuit = QuantumCircuit(N_QUBITS)
        atoms = list(mol.GetAtoms())
        backbone = atoms[:10]
        tail = atoms[10:]

        atom_to_qubit = {}
        for qubit, atom in enumerate(backbone):
            atom_to_qubit[atom.GetIdx()] = qubit
            en = EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
            circuit.ry(ALPHA * en**2, qubit)

        for group, qubit in [(tail[0::2], 10), (tail[1::2], 11)]:
            if group:
                en_sum = sum(
                    EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"])
                    for atom in group
                )
                circuit.ry((ALPHA / 2) * en_sum, qubit)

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

    # 3. Run each molecule's circuit 20 times
    names = list(MOLECULES)
    n_molecules = len(names)

    # fingerprints[molecule, repeat, outcome] stores one probability.
    fingerprints = np.zeros((n_molecules, N_REPEATS, 2**N_QUBITS))
    seeds = np.arange(BASE_SEED, BASE_SEED + n_molecules * N_REPEATS)
    seeds = seeds.reshape(n_molecules, N_REPEATS)

    for molecule_id, name in enumerate(names):
        circuit = build_circuit(MOLECULES[name])  # Built once per molecule
        print(f"Running {name}: {N_REPEATS} repeats", flush=True)

        for repeat in range(N_REPEATS):
            # Each run gets fresh shots. Rerunning the notebook reuses the same seeds.
            seed = int(seeds[molecule_id, repeat])
            sampler = AerSampler(seed=seed)
            result = sampler.run([circuit], shots=SHOTS).result()
            counts = result[0].data.meas.get_counts()

            if sum(counts.values()) != SHOTS:
                raise ValueError(f"Unexpected shot count for {name}, repeat {repeat + 1}")

            for bitstring, count in counts.items():
                outcome = int(bitstring, 2)
                fingerprints[molecule_id, repeat, outcome] = count / SHOTS

    # Save all 200 fingerprints so you can inspect them without simulating again.
    np.savez_compressed(
        "step9_fingerprints.npz",
        fingerprints=fingerprints,
        molecule_names=np.array(names),
        smiles=np.array([MOLECULES[name] for name in names]),
        seeds=seeds,
        shots=SHOTS,
    )

    # 4. Compare repeated runs of the SAME molecule
    within_distances = []

    for molecule_id, name in enumerate(names):
        # pdist compares every pair of different runs once:
        # run 1 vs run 2, run 1 vs run 3, ..., run 19 vs run 20.
        distances = pdist(fingerprints[molecule_id], metric=DISTANCE)
        within_distances.extend(distances)

        print(f"{name:12s} mean distance between its own runs: {distances.mean():.4f}")

    # 5. Compare runs of DIFFERENT molecules
    between_distances = []

    for first, second in combinations(range(n_molecules), 2):
        # For example, compare each of aspirin's 20 runs with
        # each of benzene's 20 runs. That gives 400 distances for this pair.
        distances = cdist(fingerprints[first], fingerprints[second], metric=DISTANCE)
        between_distances.extend(distances.ravel())

    # 6. Apply the Step 9 decision rule
    mean_within = np.mean(within_distances)
    mean_between = np.mean(between_distances)

    if mean_within == 0:
        raise ValueError("All within-molecule distances are zero. Check repeat sampling.")

    ratio = mean_between / mean_within
    meets_rule = ratio >= STABILITY_THRESHOLD

    summary = pd.DataFrame(
        [
            {
                "Distance metric": DISTANCE,
                "Molecules": n_molecules,
                "Repeats per molecule": N_REPEATS,
                "Shots per repeat": SHOTS,
                "Within-molecule comparisons": len(within_distances),
                "Between-molecule comparisons": len(between_distances),
                "Mean within-molecule distance": mean_within,
                "Mean between-molecule distance": mean_between,
                "Between / within ratio": ratio,
                "Stability threshold": STABILITY_THRESHOLD,
                "Meets stability rule": meets_rule,
            }
        ]
    )

    summary.to_csv("step9_stability_summary.csv", index=False)

    print("\nSTEP 9 RESULTS")
    print(summary.T.to_string(header=False))
    print(f"\nDifferent molecules were {ratio:.3f} times as far apart on average")
    print("as repeated runs of the same molecule.")
    print("Verdict:", "Meets the stability rule" if meets_rule else "Below the stability threshold")

    from scipy.spatial.distance import pdist, squareform

    with np.load("step9_fingerprints.npz") as saved:
        fingerprints = saved["fingerprints"]  # 10 molecules × 20 runs × 4096 outcomes
        names = saved["molecule_names"]

    n_molecules, n_repeats, n_outcomes = fingerprints.shape
    X = fingerprints.reshape(n_molecules * n_repeats, n_outcomes)
    labels = np.repeat(names, n_repeats)  # One molecule name per run

    rows = []

    for metric in exp.settings["per_molecule_distances"]:
        distances = squareform(pdist(X, metric=metric))

        # A run cannot choose itself as its closest neighbour.
        np.fill_diagonal(distances, np.inf)

        for name in names:
            own = np.flatnonzero(labels == name)

            # 1. Mean distance among this molecule's 20 runs.
            own_distances = distances[np.ix_(own, own)]
            unique_pairs = np.triu_indices(len(own), k=1)
            within = own_distances[unique_pairs].mean()

            # 2. Compare this molecule with each of the other nine.
            mean_to_other = {}
            for other_name in names:
                if other_name == name:
                    continue
                other = np.flatnonzero(labels == other_name)
                mean_to_other[other_name] = distances[np.ix_(own, other)].mean()

            closest_name = min(mean_to_other, key=mean_to_other.get)
            closest_distance = mean_to_other[closest_name]

            # 3. For each of the 20 runs, identify its closest individual run.
            # If runs tie, share credit equally among the tied neighbours.
            run_distances = distances[own]
            minimum = run_distances.min(axis=1, keepdims=True)
            tied = np.isclose(run_distances, minimum, rtol=0, atol=1e-12)
            correct_credit = tied[:, own].sum(axis=1) / tied.sum(axis=1)

            rows.append(
                {
                    "Distance": metric,
                    "Molecule": name,
                    "Closest other molecule": closest_name,
                    "Mean within distance": within,
                    "Mean distance to closest other": closest_distance,
                    "Closest other / within": closest_distance / within if within > 0 else np.nan,
                    "Identification (%)": 100 * correct_credit.mean(),
                }
            )

    details = pd.DataFrame(rows)
    details.to_csv("step9_per_molecule_stability.csv", index=False)

    for metric, table in details.groupby("Distance", sort=False):
        print(f"\n{metric.upper()} — smallest separation first")
        print(table.sort_values("Closest other / within").round(3).to_string(index=False))
        print(f"Overall identification: {table['Identification (%)'].mean():.1f}%")


if __name__ == "__main__":
    launch(__file__, main)
