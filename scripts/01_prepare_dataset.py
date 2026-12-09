"""Command-line version of notebooks/01_prepare_dataset.ipynb."""

from _experiment import launch


def main(exp):
    import pandas as pd
    from rdkit import Chem

    if not exp.archive:
        print(f"Prepared all {exp.n} input rows in {exp.data}.")
        return

    # Reproduce the original selection and verify molecule order and labels.
    settings = exp.settings
    df = pd.read_csv(exp.raw).dropna(subset=settings["drop_missing"])
    df = df[
        df["smiles"].apply(
            lambda s: (
                Chem.MolFromSmiles(s) is not None
                and len(s) < settings["smiles_length_strictly_below"]
            )
        )
    ]
    selected = pd.concat(
        [
            df[df["p_np"] == label].sample(
                settings["sample_per_class"], random_state=exp.seeds["sample_per_class"]
            )
            for label in settings["sample_class_order"]
        ]
    ).sample(frac=settings["shuffle_frac"], random_state=exp.seeds["final_shuffle"])
    selected = selected.reset_index(drop=True)
    if not selected[["smiles", "p_np"]].equals(exp.df):
        raise ValueError("Selection differs from the archived molecule order or labels.")
    selected.insert(0, "S.No", range(1, len(selected) + 1))
    selected.to_csv(exp.run["output_files"][0].split("/")[-1], index=False)
    print(f"Verified {len(selected)} rows against the archived SMILES and labels.")
    print(selected["p_np"].value_counts().to_string())


if __name__ == "__main__":
    launch(__file__, main)
