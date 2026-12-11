"""Score paired class assignment using only frozen checkpoint predictions."""
import argparse
from collections import defaultdict, deque
import heapq
import itertools
import json
from pathlib import Path
import statistics

import numpy as np


SEEDS = tuple(range(5))
POLICIES = ("full", "crop")
MIN_PAIRS = 1500
MIN_ADVANTAGE = 0.05
T_CRITICAL = 2.7764451051977987


def match_pairs(labels, full_codes, crop_codes):
    groups = defaultdict(lambda: defaultdict(deque))
    for i, (label, full, crop) in enumerate(zip(labels, full_codes, crop_codes, strict=True)):
        groups[int(full), int(crop)][int(label)].append(i)
    pairs = []
    candidates = 0
    for key in sorted(groups):
        classes = groups[key]
        sizes = [len(queue) for queue in classes.values()]
        candidates += sum(a * b for a, b in itertools.combinations(sizes, 2))
        heap = [(-len(queue), label) for label, queue in classes.items()]
        heapq.heapify(heap)
        expected = min(sum(sizes) // 2, sum(sizes) - max(sizes))
        start = len(pairs)
        while len(heap) >= 2:
            a, b = heapq.heappop(heap), heapq.heappop(heap)
            pairs.append(sorted((classes[a[1]].popleft(), classes[b[1]].popleft())))
            for neg_size, label in (a, b):
                if neg_size < -1:
                    heapq.heappush(heap, (neg_size + 1, label))
        assert len(pairs) - start == expected
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2), candidates


def assignment(labels, logits, pairs):
    a, b = pairs.T
    logits = np.asarray(logits, dtype=np.float64)
    margin = logits[a, labels[a]] + logits[b, labels[b]] - logits[a, labels[b]] - logits[b, labels[a]]
    wins = int(np.count_nonzero(margin > 0))
    ties = int(np.count_nonzero(margin == 0))
    losses = len(margin) - wins - ties
    return {"wins": wins, "ties": ties, "losses": losses,
            "accuracy": (wins + 0.5 * ties) / len(margin) if len(margin) else None}


def summarize(rows):
    if [row["seed"] for row in rows] != list(SEEDS):
        raise ValueError("expected five seeds in order")
    eligible = all(row["pairs"] >= MIN_PAIRS for row in rows)
    decision = {"coverage_pass": eligible}
    if not eligible:
        return decision
    for policy in POLICIES:
        values = [row[policy]["accuracy"] for row in rows]
        decision[policy + "_above_baseline_consistently"] = all(value >= 0.5 + MIN_ADVANTAGE for value in values)
    diffs = [row["full"]["accuracy"] - row["crop"]["accuracy"] for row in rows]
    m, sd = statistics.mean(diffs), statistics.stdev(diffs)
    radius = T_CRITICAL * sd / len(diffs)**0.5
    decision.update(full_advantage_consistent=all(d >= MIN_ADVANTAGE for d in diffs),
                    crop_advantage_consistent=all(d <= -MIN_ADVANTAGE for d in diffs),
                    paired_mean=m, paired_sample_sd=sd, paired_t95=[m-radius, m+radius])
    return decision


def evaluate(directory, canonical_path):
    rows = []
    all_pairs = {}
    with np.load(canonical_path, allow_pickle=False) as canonical:
        for seed in SEEDS:
            records = {}
            for policy in POLICIES:
                run = f"cb_V128_{policy}_b0.3_s{seed}"
                with np.load(directory / f"{run}.npz", allow_pickle=False) as result:
                    records[policy] = {key: result[key] for key in result.files}
                record = records[policy]
                labels, codes, logits = (record[key] for key in ("labels", "codes", "logits"))
                ref = canonical[run + ":codes"]
                if labels.shape != (10000,) or np.any(np.bincount(labels, minlength=10) != 1000):
                    raise ValueError(f"{run}: unexpected test labels")
                if codes.shape != (10000,) or np.any((codes < 0) | (codes >= 128)):
                    raise ValueError(f"{run}: invalid symbol output")
                if logits.shape != (10000, 10) or not np.isfinite(logits).all():
                    raise ValueError(f"{run}: invalid probe output")
                if ref.shape != codes.shape or np.count_nonzero(ref != codes) > 10:
                    raise ValueError(f"{run}: symbol parity below 99.9%")
                if abs(float(np.mean(logits.argmax(1) == labels)) - float(record["reference_accuracy"])) > 0.005:
                    raise ValueError(f"{run}: probe replay differs by more than 0.5 percentage points")
            f, c = (records[p] for p in POLICIES)
            if not np.array_equal(f["labels"], c["labels"]):
                raise ValueError(f"seed {seed}: test labels disagree")
            labels = f["labels"]
            pairs, candidates = match_pairs(labels, f["codes"], c["codes"])
            a, b = pairs.T
            assert len(np.unique(pairs)) == 2 * len(pairs)
            assert np.all(labels[a] != labels[b])
            assert all(np.all(records[p]["codes"][a] == records[p]["codes"][b]) for p in POLICIES)
            all_pairs[str(seed)] = pairs.tolist()
            row = {"seed": seed, "pairs": len(pairs), "candidate_pairs": candidates,
                   "coverage": 2 * len(pairs) / len(labels), "message_accuracy": 0.5}
            for policy, record in records.items():
                metrics = assignment(labels, record["logits"], pairs)
                metrics.update(whole_test_accuracy=float(np.mean(record["logits"].argmax(1) == labels)),
                               reference_accuracy=float(record["reference_accuracy"]),
                               checkpoint_sha256=str(record["checkpoint_sha256"]),
                               symbol_mismatches=int(np.count_nonzero(canonical[f"cb_V128_{policy}_b0.3_s{seed}:codes"] != record["codes"])))
                row[policy] = metrics
            row["difference"] = row["full"]["accuracy"] - row["crop"]["accuracy"] if len(pairs) else None
            rows.append(row)
    return {"rows": rows, "decision": summarize(rows), "pairs_by_seed": all_pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.directory, args.canonical)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
