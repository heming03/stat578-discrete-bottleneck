"""Independently check the saved pair scores and matching coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def audit(directory):
    report = json.loads((directory / "verdict.json").read_text())
    assert [row["seed"] for row in report["rows"]] == list(range(5))
    differences = []
    for row in report["rows"]:
        seed = row["seed"]
        datasets = {
            p: np.load(directory / f"cb_V128_{p}_b0.3_s{seed}.npz", allow_pickle=False)
            for p in ("full", "crop")
        }
        try:
            full, crop = datasets.values()
            labels = full["labels"]
            assert np.array_equal(labels, crop["labels"])
            group = np.stack([full["codes"], crop["codes"]], axis=1)
            groups = Counter(map(tuple, group))
            label_groups = Counter((*g, int(y)) for g, y in zip(group, labels, strict=True))
            max_per_group = Counter()
            for (f, c, _), n in label_groups.items():
                max_per_group[f, c] = max(max_per_group[f, c], n)
            upper_bound = sum(min(n // 2, n - max_per_group[g]) for g, n in groups.items())
            combination_count = lambda counts: sum(n * (n - 1) // 2 for n in counts)
            cross_class = combination_count(groups.values()) - combination_count(label_groups.values())
            pairs = np.asarray(report["pairs_by_seed"][str(seed)], dtype=np.int64).reshape(-1, 2)
            i, j = pairs.T
            assert np.unique(pairs).size == 2 * upper_bound
            assert row["pairs"] == len(pairs) == upper_bound
            assert row["candidate_pairs"] == cross_class
            assert row["coverage"] == 2 * upper_bound / len(labels)
            assert np.all((pairs >= 0) & (pairs < len(labels))) and np.all(labels[i] != labels[j])
            assert np.all(group[i] == group[j])
            outcomes = {}
            for p, data in datasets.items():
                assert str(data["checkpoint_sha256"]) == row[p]["checkpoint_sha256"]
                l = data["logits"].astype(np.float64)
                actual = l[i, labels[i]] + l[j, labels[j]]
                flipped = l[i, labels[j]] + l[j, labels[i]]
                results = Counter(np.sign(actual - flipped).tolist())
                assert (row[p]["wins"], row[p]["ties"], row[p]["losses"]) == (
                    results[1.0], results[0.0], results[-1.0])
                outcomes[p] = (results[1.0] + 0.5 * results[0.0]) / len(pairs)
                assert row[p]["accuracy"] == outcomes[p]
            differences.append(outcomes["full"] - outcomes["crop"])
            assert row["difference"] == differences[-1]
            print(f"seed {seed}: {upper_bound} disjoint pairs, {row['coverage']:.2%} coverage, "
                  f"{outcomes['full']:.2%} full, {outcomes['crop']:.2%} crop, "
                  f"{differences[-1] * 100:+.2f} pp")
        finally:
            for data in datasets.values():
                data.close()
    if report["decision"]["coverage_pass"]:
        m, sd = mean(differences), stdev(differences)
        assert report["decision"]["paired_mean"] == m
        assert report["decision"]["paired_sample_sd"] == sd
        print(f"five-seed paired mean {m * 100:+.2f} pp; sample SD {sd * 100:.2f} pp")
    print("Independent coverage and score audit passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
