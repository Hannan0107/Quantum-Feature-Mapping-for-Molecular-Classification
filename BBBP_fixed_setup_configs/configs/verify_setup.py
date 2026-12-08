"""Verify the archived molecule CSV and train/test splits from any working directory."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def verify(config_dir):
    setup = json.loads((config_dir / "fixed_setup.json").read_text())
    root = config_dir.parent
    dataset = setup["datasets"]["fixed_250"]
    for item in [dataset, *setup["split_sets"].values()]:
        path = root / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"File bytes differ from the archived version: {path}")

    with (root / dataset["path"]).open(newline="", encoding="utf-8-sig") as handle:
        labels = [r[dataset["label_column"]] for r in csv.DictReader(handle)]
    if len(labels) != dataset["row_count"] or Counter(labels) != dataset["class_counts"]:
        raise ValueError("Unexpected label counts in the molecule CSV.")
    all_rows = list(range(len(labels)))
    seen = set()
    for kind, spec in setup["split_sets"].items():
        splits = json.loads((root / spec["path"]).read_text())
        if len(splits) != spec["n_splits"]:
            raise ValueError(f"Wrong number of splits in {spec['path']}")
        for i, split in enumerate(splits):
            train, test = split["train_idx"], split["test_idx"]
            if (split["split"] != i or len(train) != spec["n_train"]
                    or len(test) != spec["n_test"] or sorted(train + test) != all_rows):
                raise ValueError(f"Invalid row partition in {kind}, split {i}")
            test_counts = Counter(labels[j] for j in test)
            if test_counts != {label: spec["test_per_class"] for label in dataset["class_counts"]}:
                raise ValueError(f"Unexpected test balance in {kind}, split {i}")
            key = tuple(sorted(test))
            if key in seen:
                raise ValueError(f"Repeated test set in {kind}, split {i}")
            seen.add(key)
        print(f"{spec['path']}: {len(splits)} checked splits")
    print(f"Verified the fixed {len(labels)} rows and {len(seen)} distinct test partitions.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
