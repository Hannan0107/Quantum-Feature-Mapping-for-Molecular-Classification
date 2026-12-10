"""Command-line version of notebooks/07_decision_rule_inputs.ipynb."""

from _experiment import launch


def main(exp):
    import json

    import numpy as np
    import pandas as pd

    METRICS_FILE = "baseline_test_metrics_100_splits.csv"
    SPLITS_FILE = exp.split_file
    REFERENCE = "Quantum Simulator"
    CONTROL = "Classical (RF)"

    MATCH_MARGIN = exp.settings["match_margin"]
    CLEARLY_WORSE_MARGIN = exp.settings["clearly_worse_margin"]

    # --- 1. Per-split accuracies, one column per method ---
    df = pd.read_csv(exp.input_paths[METRICS_FILE])
    accuracy = df.pivot(index="Split", columns="Method", values="Accuracy")
    reference = accuracy[REFERENCE].to_numpy()
    control = accuracy[CONTROL].to_numpy()
    n_splits = len(reference)
    if accuracy.index.tolist() != list(range(len(exp.folds))) or accuracy.isna().any().any():
        raise ValueError("Missing or invalid baseline split scores.")

    # --- 2. Fold sizes, read rather than assumed ---
    with open(SPLITS_FILE) as f:
        saved_splits = json.load(f)
    n_test = len(saved_splits[0]["test_idx"])
    n_train = len(saved_splits[0]["train_idx"])

    print(f"Read {len(df)} rows ({n_splits} splits) from {METRICS_FILE}")
    print(f"Fold sizes: {n_train} training, {n_test} testing")

    # --- 3. Paired differences and the corrected standard error ---
    d = reference - control
    sd = d.std(ddof=1)

    naive_se = sd / np.sqrt(n_splits)
    ratio = n_test / n_train
    correction = np.sqrt(1 / n_splits + ratio)
    corrected_se = sd * correction
    resolution = 1 / n_test
    from scipy.stats import t

    critical = t.ppf(0.975, n_splits - 1)

    print("\n" + "=" * 68)
    print("INPUTS FOR THE STEP 3 DECISION-RULE DOCUMENT")
    print("=" * 68)

    print(f"\nReference arm ({REFERENCE})")
    print(f"  mean accuracy over {n_splits} splits   {reference.mean():.4f}")
    print(f"  standard deviation               {reference.std(ddof=1):.4f}")

    print("\nMetric resolution")
    print(f"  one test molecule = 1/{n_test}         {resolution:.4f}")

    print(f"\nPaired difference ({REFERENCE} minus {CONTROL})")
    print(f"  mean difference                  {d.mean():+.4f}")
    print(f"  sd of per-split differences      {sd:.4f}")
    print(f"  reference better on              {(d > 0).sum()}/{n_splits} splits")
    print(f"  control better on                {(d < 0).sum()}/{n_splits} splits")
    print(f"  tied on                          {(d == 0).sum()}/{n_splits} splits")

    print("\nStandard error of the mean difference")
    print(f"  naive, sd/sqrt(n)                {naive_se:.4f}")
    print(f"  n_test/n_train                   {ratio:.4f}")
    print(f"  correction factor                {correction:.4f}")
    print(f"  Nadeau-Bengio corrected SE       {corrected_se:.4f}")
    print(
        f"  95% interval on the difference   "
        f"[{d.mean() - critical * corrected_se:+.4f}, {d.mean() + critical * corrected_se:+.4f}]"
    )

    # --- 4. Where the proposed bands fall in absolute accuracy ---
    ref = reference.mean()
    print("\n" + "-" * 68)
    print(f"PROPOSED BANDS, relative to the reference at {ref:.4f}")
    print("-" * 68)
    print(f"  exceeds        above {ref + MATCH_MARGIN:.4f}")
    print(f"  matches        {ref - MATCH_MARGIN:.4f} to {ref + MATCH_MARGIN:.4f}")
    print(f"  inconclusive   {ref - CLEARLY_WORSE_MARGIN:.4f} to {ref - MATCH_MARGIN:.4f}")
    print(f"  clearly worse  below {ref - CLEARLY_WORSE_MARGIN:.4f}")

    if corrected_se == 0:
        print("The gaps are constant. Margin-to-SE ratios are undefined.")
    else:
        print(
            f"\n  match {MATCH_MARGIN} = {MATCH_MARGIN * n_test:.1f} test molecules, "
            f"{MATCH_MARGIN / corrected_se:.2f}x the corrected SE"
        )
        print(
            f"  clearly worse {CLEARLY_WORSE_MARGIN} = {CLEARLY_WORSE_MARGIN * n_test:.1f} test molecules, "
            f"{CLEARLY_WORSE_MARGIN / corrected_se:.2f}x the corrected SE"
        )

    # --- 5. Save the per-split differences so the calculation is auditable ---
    pd.DataFrame(
        {
            "Split": accuracy.index,
            REFERENCE: reference,
            CONTROL: control,
            "Difference": d,
        }
    ).to_csv("decision_rule_inputs.csv", index=False)
    print("\nWrote decision_rule_inputs.csv")


if __name__ == "__main__":
    launch(__file__, main)
