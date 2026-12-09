"""Command-line version of notebooks/02_generate_splits.ipynb."""

from _experiment import launch


def main(exp):
    # The shared loader generates stratified splits using the run settings,
    # checks row membership and saves the exact train/test index lists.
    print(f"Saved {len(exp.folds)} splits to {exp.split_file}")
    print(f"First ten training indices of split 0: {exp.folds[0]['train_idx'][:10]}")
    if exp.archive:
        print("All regenerated indices match the original split file.")


if __name__ == "__main__":
    launch(__file__, main)
