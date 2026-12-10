"""Command-line version of notebooks/11_encoding_collisions.ipynb."""

from _experiment import launch


def main(exp):
    import hashlib
    import json
    import platform
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from rdkit import Chem, rdBase

    # ============================================================
    # 1. Files and settings from Step 5
    # ============================================================

    FIXED_FILE = exp.input_paths["bbbp_77_features.csv"]
    RAW_FILE = exp.raw
    RAW_URL = exp.setup["datasets"]["raw_BBBP"]["url"]
    ALPHA = exp.circuit["alpha"]
    N_BACKBONE = 10
    ANGLE_SCALE = exp.settings["angle_grid_multiplier"]
    EN_MAP = exp.circuit["electronegativity"]

    # Same column order as Step 5:
    # 12 rotations + 45 backbone pairs + 20 backbone-to-summary pairs.
    pairs = [(a, b) for a in range(10) for b in range(a + 1, 10)]
    pairs += [(a, b) for a in range(10) for b in (10, 11)]

    columns = [f"rotation_{q}" for q in range(12)]
    columns += [f"bond_{a}_{b}" for a, b in pairs]

    pair_column = {pair: 12 + i for i, pair in enumerate(pairs)}
    assert len(columns) == 77

    # ============================================================
    # 2. Generate the 77 numbers for one molecule
    # ============================================================

    def encode(mol):
        angles = np.zeros(77)
        atoms = list(mol.GetAtoms())
        values = [
            EN_MAP.get(atom.GetSymbol(), exp.circuit["unknown_element_fallback"]) for atom in atoms
        ]

        backbone = {atom.GetIdx(): q for q, atom in enumerate(atoms[:N_BACKBONE])}

        # Individual rotations for the first ten atoms.
        for q, en in enumerate(values[:N_BACKBONE]):
            angles[q] = ALPHA * en**2

        # The two summary rotations.
        tail = values[N_BACKBONE:]
        angles[10] = (ALPHA / 2) * sum(tail[0::2])
        angles[11] = (ALPHA / 2) * sum(tail[1::2])

        # Bond angles. Repeated gates on the same pair add together.
        for bond in mol.GetBonds():
            a = backbone.get(bond.GetBeginAtomIdx())
            b = backbone.get(bond.GetEndAtomIdx())
            angle = bond.GetBondTypeAsDouble() / 2

            if a is not None and b is not None:
                pair = tuple(sorted((a, b)))
                angles[pair_column[pair]] += angle

            elif a is not None or b is not None:
                q = a if a is not None else b
                angles[pair_column[(q, 10)]] += angle
                angles[pair_column[(q, 11)]] += angle

            # A tail-to-tail bond contributes no gate in the original encoder.

        return angles

    def encoding_key(values):
        """Make one comparison key from all 77 feature values."""
        angles = np.asarray(values, dtype=float)

        if angles.shape != (77,) or not np.isfinite(angles).all():
            raise ValueError("Expected 77 finite angles.")

        # With the fixed Step 5 constants, angles lie on a 0.00001-radian grid.
        # Integer keys prevent tiny floating-point differences from hiding a match.
        ticks = np.rint(angles * ANGLE_SCALE).astype(np.int64)

        if not np.allclose(
            angles, ticks / ANGLE_SCALE, atol=exp.settings["absolute_tolerance"], rtol=0
        ):
            raise ValueError("An angle falls outside the expected Step 5 precision.")

        return tuple(ticks)

    # ============================================================
    # 3. Identify structures and assign matching encodings the same ID
    # ============================================================

    def prepare_rows(frame, use_saved):
        frame = frame.copy()
        frame["p_np"] = pd.to_numeric(frame["p_np"], errors="coerce")

        encoding_ids = {}
        rows = []
        skipped = []

        for row_id, record in enumerate(frame.to_dict("records")):
            smiles = record["smiles"]
            label = record["p_np"]

            if label not in (0, 1):
                skipped.append((row_id, smiles, "Missing or invalid label"))
                continue

            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            if mol is None or mol.GetNumAtoms() == 0:
                skipped.append((row_id, smiles, "Missing or invalid SMILES"))
                continue

            # Encode using the molecule's original SMILES atom order.
            key = encoding_key(encode(mol))

            if use_saved:
                # Check the new encoder against the actual saved Step 5 row.
                saved_key = encoding_key([record[col] for col in columns])
                if key != saved_key:
                    raise ValueError(f"Step 5 feature mismatch at source row {row_id}.")
                key = saved_key

            if key not in encoding_ids:
                encoding_ids[key] = len(encoding_ids)

            # Canonical SMILES identifies the structure. Stereochemistry and
            # salt fragments are retained.
            structure = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

            rows.append(
                {
                    "source_row": row_id,
                    "smiles": smiles,
                    "structure": structure,
                    "label": int(label),
                    "encoding_id": encoding_ids[key],
                    "n_heavy_atoms": mol.GetNumHeavyAtoms(),
                    "n_encoded_atoms": mol.GetNumAtoms(),
                    # The original encoder takes the first ten atoms in mol.GetAtoms().
                    "has_tail": mol.GetNumAtoms() > N_BACKBONE,
                }
            )

        if not rows:
            raise ValueError("No valid labelled molecules were found.")

        if use_saved and skipped:
            raise ValueError(f"Unexpected invalid rows in the fixed dataset: {skipped}")

        skipped_df = pd.DataFrame(skipped, columns=["source_row", "smiles", "reason"])
        return pd.DataFrame(rows), skipped_df

    # ============================================================
    # 4. Count collisions and calculate the accuracy ceiling
    # ============================================================

    def analyze(frame, name, use_saved):
        rows, skipped = prepare_rows(frame, use_saved)

        # Everyone in an encoding group has the same 77 numbers.
        groups = rows.groupby("encoding_id").agg(
            n_rows=("label", "size"),
            n_structures=("structure", "nunique"),
            n_ones=("label", "sum"),
        )

        groups["n_zeros"] = groups["n_rows"] - groups["n_ones"]

        # Example: a group with 3 zeros and 2 ones forces at least 2 errors.
        groups["forced_errors"] = groups[["n_zeros", "n_ones"]].min(axis=1)

        # A distinct-molecule collision requires at least two structures.
        groups["collision"] = groups["n_structures"] >= 2
        groups["conflicting_collision"] = groups["collision"] & (groups["forced_errors"] > 0)

        members = rows.join(groups, on="encoding_id")

        # Count errors already forced within the same structure and encoding
        # because repeated records carry opposite labels.
        per_structure = rows.groupby(["encoding_id", "structure"])["label"].agg(["size", "sum"])
        ones = per_structure["sum"]
        zeros = per_structure["size"] - ones
        duplicate_errors = int(np.minimum(zeros, ones).sum())

        errors = int(groups["forced_errors"].sum())
        n = len(rows)

        # Has the same structure appeared with two or more different encodings?
        encodings_per_structure = rows.groupby("structure")["encoding_id"].nunique()
        multi_ids = encodings_per_structure[encodings_per_structure > 1].index

        collisions = members[members["collision"]]
        conflicts = members[members["conflicting_collision"]]

        summary = {
            "Dataset": name,
            "Input rows": len(frame),
            "Valid labelled rows": n,
            "Skipped rows": len(skipped),
            "Distinct structures": rows["structure"].nunique(),
            "Unique 77-number encodings": len(groups),
            "Collision groups": int(groups["collision"].sum()),
            "Distinct structures in collisions": collisions["structure"].nunique(),
            "Collision groups with both labels": int(groups["conflicting_collision"].sum()),
            "Distinct structures in conflicting collisions": conflicts["structure"].nunique(),
            "Structures observed with multiple encodings": len(multi_ids),
            "Unavoidable row errors": errors,
            "Errors already forced within the same structure and encoding": duplicate_errors,
            "Additional errors from merging distinct structures": errors - duplicate_errors,
            "Accuracy ceiling": 1 - errors / n,
            f"Ceiling at least {100 * exp.settings['ceiling_drop_threshold']:g} percentage points below perfect": errors
            / n
            >= exp.settings["ceiling_drop_threshold"],
        }

        # Report denominators and percentages for the molecule-size comparison.
        for has_tail, title in [(False, "Without tail"), (True, "With tail")]:
            part = members[members["has_tail"] == has_tail]
            total = part["structure"].nunique()
            affected = part.loc[part["collision"], "structure"].nunique()

            summary[f"{title} - distinct structures"] = total
            summary[f"{title} - structures in collisions"] = affected
            summary[f"{title} - percent in collisions"] = (
                100 * affected / total if total else np.nan
            )

        # Save the actual rows so each reported finding can be inspected.
        prefix = f"step7_{name}"

        details = members[members["collision"] | (members["forced_errors"] > 0)]
        details.sort_values(["encoding_id", "source_row"]).to_csv(
            f"{prefix}_collision_details.csv", index=False
        )

        multiple = rows[rows["structure"].isin(multi_ids)]
        multiple.sort_values(["structure", "encoding_id", "source_row"]).to_csv(
            f"{prefix}_multiple_encodings.csv", index=False
        )

        skipped.to_csv(f"{prefix}_skipped_rows.csv", index=False)

        return summary

    # ============================================================
    # 5. Run the selected dataset first, then the full raw dataset
    # ============================================================

    if not FIXED_FILE.is_file():
        raise FileNotFoundError(f"Run script 09 to create: {FIXED_FILE}")

    fixed = pd.read_csv(FIXED_FILE, float_precision="round_trip")

    required = {"source_row", "smiles", "p_np", *columns}
    missing = required.difference(fixed.columns)
    if missing:
        raise ValueError(f"Columns missing from the Step 5 CSV: {sorted(missing)}")

    if fixed["source_row"].tolist() != list(range(exp.n)) or not fixed[["smiles", "p_np"]].equals(
        exp.df
    ):
        raise ValueError("Step 5 row order, SMILES or labels differ from this dataset.")
    fixed_summary = analyze(fixed, exp.name, use_saved=True)
    print(f"All {exp.n} recomputed encodings matched the saved Step 5 features.")

    raw = pd.read_csv(RAW_FILE)
    if not {"smiles", "p_np"}.issubset(raw.columns):
        raise ValueError("The raw BBBP file must contain 'smiles' and 'p_np'.")

    # Analyze all valid labelled raw rows. No SMILES length filter or class sampling.
    print(f"Checking raw BBBP: {len(raw)} input rows...")
    raw_summary = analyze(raw, "raw_BBBP", use_saved=False)

    summary_df = pd.DataFrame([fixed_summary, raw_summary]).set_index("Dataset")
    summary_df.to_csv("step7_collision_summary.csv")

    print("\nSTEP 7 RESULTS")
    print(summary_df.T.to_string())

    # ============================================================
    # 6. Record which files and settings produced these results
    # ============================================================

    config = {
        "experiment": "Step 7 - 77-feature encoding collisions",
        "raw_data_reference_url": RAW_URL,
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (FIXED_FILE, RAW_FILE)
        },
        "versions": {
            "python": platform.python_version(),
            "rdkit": rdBase.rdkitVersion,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "alpha": ALPHA,
        "backbone_atoms": N_BACKBONE,
        "electronegativity": EN_MAP,
        "fallback_electronegativity": exp.circuit["unknown_element_fallback"],
        "angle_integer_scale": ANGLE_SCALE,
        "feature_columns": columns,
        "structure_identity": "RDKit canonical isomeric SMILES, salt fragments retained",
        "raw_row_policy": "Use all valid labelled rows; preserve original atom order",
        "ceiling_loss_threshold": exp.settings["ceiling_drop_threshold"],
    }

    with open("step7_collision_config.json", "w") as file:
        json.dump(config, file, indent=2)

    print("\nSaved step7_collision_summary.csv and step7_collision_config.json")


if __name__ == "__main__":
    launch(__file__, main)
