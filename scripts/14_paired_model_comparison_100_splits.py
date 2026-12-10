"""Command-line version of notebooks/14_paired_model_comparison_100_splits.ipynb."""

from _experiment import launch


def main(exp):
    import numpy as np
    import pandas as pd
    from scipy.stats import t

    # ============================================================
    # 1. Settings
    # ============================================================

    DATA = exp.out
    N_SPLITS = len(exp.splits)
    N_TRAIN = exp.n_train
    N_TEST = exp.n_test
    REFERENCE = exp.settings["reference"]

    MORGAN = "Classical (RF)"

    METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

    # ============================================================
    # 2. Check that every model has exactly one row per split
    # ============================================================

    def check_scores(frame, group_column, names, filename):
        expected = pd.MultiIndex.from_product(
            [names, range(N_SPLITS)], names=[group_column, "Split"]
        )

        scores = frame.set_index([group_column, "Split"])[METRICS]

        if (
            not scores.index.is_unique
            or len(scores) != len(expected)
            or not expected.isin(scores.index).all()
        ):
            raise ValueError(f"{filename}: unexpected, missing, or repeated model/split rows.")

        scores = scores.reindex(expected).apply(pd.to_numeric, errors="raise")
        values = scores.to_numpy(dtype=float)

        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{filename}: a metric is missing or outside [0, 1].")

        return scores.reset_index()

    # ============================================================
    # 3. Load results from notebooks 05, 08, 09 and 10
    # ============================================================

    inputs = {
        "baseline_test_metrics_100_splits.csv": [
            REFERENCE,
            MORGAN,
        ],
        "size_only_test_metrics_100_splits.csv": [
            "Size (heavy-atom count)",
            "Size (CZ-gate count)",
            "Size (both)",
        ],
        "step5_test_metrics_100_splits.csv": [
            "RBF SVM (77 features)",
            "Random Forest (77 features)",
        ],
        "step6_no_rxx_test_metrics_100_splits.csv": [
            "Quantum simulator without RXX",
        ],
    }

    tables = []

    for filename, methods in inputs.items():
        frame = pd.read_csv(exp.input_paths[filename])
        checked = check_scores(frame, "Method", methods, filename)
        tables.append(checked)

    # Keep the original quantum accuracy for each of the saved splits.
    baseline = tables[0]
    reference = baseline.loc[baseline["Method"] == REFERENCE, ["Split", "Accuracy"]].rename(
        columns={"Accuracy": "Quantum accuracy"}
    )

    # ============================================================
    # 4. Load notebook 12 and average the five shuffle seeds
    #    WITHIN each split
    # ============================================================

    filename = "step8_split_metrics.csv"
    order_scores = pd.read_csv(exp.input_paths[filename])

    # Notebook 12 uses shorter names for these two columns.
    order_scores = order_scores.rename(columns={"AUC": "AUC-ROC", "F1": "F1-Score"})

    # Use the overall result on all test molecules.
    order_scores = order_scores.loc[order_scores["Group"] == exp.settings["shuffle_group"]]

    if not order_scores["n_test"].eq(N_TEST).all():
        raise ValueError("Wrong test count in Step 8 overall scores.")

    seeds = exp.settings["shuffle_orders"]

    order_scores = check_scores(order_scores, "Order", ["original", *seeds], filename)

    # Check that the original-order rerun agrees with notebook 05 on every split.
    original = order_scores.loc[order_scores["Order"] == "original"].merge(
        reference, on="Split", validate="one_to_one"
    )

    if not np.allclose(original["Accuracy"], original["Quantum accuracy"], atol=1e-12, rtol=0):
        raise ValueError("Step 8 original-order accuracy differs from the baseline by split.")

    # This produces 100 rows: one average of five seeds for each split.
    shuffled = order_scores.loc[order_scores["Order"].isin(seeds)]
    shuffled = shuffled.groupby("Split", as_index=False)[METRICS].mean()
    shuffled["Method"] = f"Shuffled atom order ({len(seeds)}-seed mean)"

    tables.append(shuffled)

    # ============================================================
    # 5. Compare each model with the simulator on the SAME split
    # ============================================================

    paired = pd.concat(tables, ignore_index=True).merge(
        reference, on="Split", validate="many_to_one"
    )

    # Positive gap = the control scored higher on that split.
    # Negative gap = the quantum simulator scored higher.
    paired["Accuracy gap"] = paired["Accuracy"] - paired["Quantum accuracy"]

    # ============================================================
    # 6. Apply your decision rules to each model's MEAN gap
    # ============================================================

    def verdict(gap, margin):
        gap = round(
            gap, exp.settings["tie_round_decimals"]
        )  # Prevent floating-point noise at a boundary.

        if gap > margin:
            return "Exceeds"
        if gap >= -margin:
            return "Matches"
        if gap >= exp.settings["comparison"]["clearly_worse_below"]:
            return "Inconclusive"
        return "Clearly worse"

    # ============================================================
    # 7. Create the final comparison table
    # ============================================================

    summary_rows = []
    critical_t = t.ppf((1 + exp.settings["comparison"]["confidence_level"]) / 2, df=N_SPLITS - 1)

    for method, group in paired.groupby("Method", sort=False):
        row = {"Method": method}

        # Average all five test metrics across the saved splits.
        row.update(group[METRICS].mean().add_prefix("Mean ").to_dict())

        if method == REFERENCE:
            row[f"Verdict ({exp.primary:.2f})"] = "Reference"

        else:
            differences = group["Accuracy gap"]
            gap = differences.mean()
            sd = differences.std(ddof=1)

            # Nadeau–Bengio corrected standard error for overlapping splits.
            se = sd * np.sqrt(1 / N_SPLITS + N_TEST / N_TRAIN)

            # Count wins, ties and losses without floating-point rounding noise.
            signs = differences.round(exp.settings["tie_round_decimals"])

            row.update(
                {
                    "Mean gap": gap,
                    "SD of gaps": sd,
                    "Corrected SE": se,
                    "95% lower": gap - critical_t * se,
                    "95% upper": gap + critical_t * se,
                    "Wins": (signs > 0).sum(),
                    "Ties": (signs == 0).sum(),
                    "Losses": (signs < 0).sum(),
                }
            )

            for margin in [
                exp.settings["comparison"]["primary_margin"],
                *exp.settings["comparison"]["sensitivity_margins"],
            ]:
                # Your decision document marks the earlier Morgan comparison
                # as an observation because it predates the decision rules.
                row[f"Verdict ({margin:.2f})"] = (
                    exp.settings["morgan_verdict"] if method == MORGAN else verdict(gap, margin)
                )

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    for column in ["Wins", "Ties", "Losses"]:
        summary[column] = summary[column].astype("Int64")

    # ============================================================
    # 8. Save and display
    # ============================================================

    paired.to_csv(DATA / "step10_paired_results.csv", index=False)
    summary.to_csv(DATA / "step10_model_comparison.csv", index=False)

    # Round only the displayed table. The CSV retains the calculated precision.
    print(summary.round(4).to_string(index=False, na_rep="—"))
    print(f"\nSaved {len(summary)} model rows and {len(paired)} model-by-split rows.")


if __name__ == "__main__":
    launch(__file__, main)
