# Block SSP: the same-symbol analysis

This block is behind Section 4 and Table 2 of the report (the registry row is `SSP` in [`EXPERIMENT_REGISTRY.csv`](../../EXPERIMENT_REGISTRY.csv)).

Each of five seeds contributes disjoint different-class test pairs whose images both have the same symbol in the full model and the same symbol in the crop-and-flip model. Both frozen Sender backbones are scored on the same pairs, using linear probes fitted on the training split. Mean two-label assignment accuracy is 88.44% for full augmentation and 72.10% for crop-and-flip, and a symbol-only readout ties at 50%. The mean paired difference is 16.34 percentage points (descriptive 95% paired t interval 15.73 to 16.95). The matched pairs cover 32.56% to 34.16% of the test images per seed.

This is a secondary analysis of existing checkpoints with a protocol frozen before any pair was scored. A post hoc baseline scores the same probes on random pairs. For random pairs with the same classes as the matched pairs, the accuracy is 94.56% (full) and 81.78% (crop-and-flip), and over all different-class pairs it is 97.33% and 88.46%. Images that share a symbol are therefore harder for the backbone to tell apart, and the gap between the policies is larger within collisions (16.34 points) than over all pairs (8.87 points).

## Files

| file | what it is |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | the protocol, frozen before any pair was scored |
| [`EXECUTION.md`](EXECUTION.md) | what was run, and the two amendments made before the first forward pass |
| `extract_probe.py` | replays one frozen Sender and fits only its existing linear readout (GPU; ran once per checkpoint) |
| `pair_gate.py` | builds the disjoint pairs and scores the assignment from the saved predictions (the frozen gate) |
| `verify_results.py` | independent check of the pairing counts and the scores |
| `baseline_random_pairs.py` | the post hoc random-pair baseline (descriptive; not part of the protocol) |
| `write_paper_tables.py` | writes `numbers_pairs.tex` and `tab_pairs.tex` of the report from the verified results (`baseline_random_pairs.py` writes `numbers_pairs_posthoc.tex`) |
| `run.sh` | the controller that ran the ten replays on the shared GPU |
| [`results/`](results/) | `per_seed.csv` (the per-seed scores), `results/verdict.json` (the verdict of the frozen gate) with the saved predictions of the ten replays (`results/*.npz`), `local_verdict.json` (the same gate run again on the Mac), `posthoc_random_pair_baseline.json`, the controller log |
| `SHA256SUMS` | SHA-256 of the protocol and the code in force; the two `SHA256SUMS.before-*` lists are the earlier manifests, from before the two amendments described in `EXECUTION.md` |

## Reproduce the scores (CPU, a few seconds, Python with NumPy)

From the repository root:

```bash
python experiments/same_symbol_pairs/verify_results.py experiments/same_symbol_pairs/results/results
python experiments/same_symbol_pairs/pair_gate.py experiments/same_symbol_pairs/results/results game/runs_core/stability/audit_end.npz /tmp/pair-verdict.json
python experiments/same_symbol_pairs/baseline_random_pairs.py --check
python experiments/same_symbol_pairs/baseline_random_pairs.py
```

Replaying the models themselves needs the original checkpoints, which are not in the repository, and CIFAR-10.
