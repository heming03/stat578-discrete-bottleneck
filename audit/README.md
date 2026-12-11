# audit/: independent checks and the records of the project

The scripts here check the work of `game/` from the saved result files, or record it. None needs a GPU. Run them from the repository root; `make audit` runs the main ones and `make test` the tests.

## Independent recomputations

| script | what it recomputes |
|---|---|
| `recompute_headlines.py` | the headline numbers of the judged blocks, from the raw per-run files and without importing any gate or analysis code of `game/`, compared with the stored verdicts (`OK` or `MISMATCH`; output in `headline_recomputation.txt`) |
| `recompute_policy_contrast.py` | Table 1 of the report (full augmentation against crop-and-flip, paired by seed), a third time, with the Python standard library only |
| `recompute_rs_table.py` | the table of block RS (Appendix C) and the derived numbers the text quotes from it, and the five registered rules of that block |
| `audit_dissociation.py` | the audit of Section 5: use of the codebook, communication, stability and probes under eight histories of the usage-balance weight, with its own estimators; writes `dissociation_audit.{txt,json}`, `report/paper/tab_audit*.tex` and `report/paper/numbers_audit.tex` (running it again leaves them unchanged) |
| `theory_verification.py` | the finite-alphabet claims of Section 4 and Appendix A, re-derived by exact enumeration, dynamic programming and an independent Monte-Carlo (numpy only, no code of `game/`) |
| `macro_audit.py`, `number_index.py` | checks of the numbers in the text: `macro_audit.py` looks up each macro of `report/paper/numbers_final.tex` in the files its comment names; `number_index.py` indexes every number of the result summaries and lists the numbers of a text that no file explains |
| `check_hashes.py` | verifies the files whose content was pinned by a SHA-256 before it was used: the theory-prediction files, the protocol and the code of block SSP, and the cross-time play archive |
| `check_key_figure.py` | used by `bash reproduce_figures.sh key`: compares the recomputed summary and the re-drawn Figure 1 with the stored ones |

`restore_xt_raw.sh` puts the two parts of the cross-time play archive (`game/runs_core/stability/xt_raw.npz.part-*`, split for GitHub's file size limit) back together and checks its SHA-256. Run it once before the headline recomputation or the dissociation audit.

## Records

| files | what |
|---|---|
| `rule_ledger.py`, `rule_ledger.csv`, `rule_ledger_summary.txt` | the track record of the registered rules: every rule of every gate, with its mechanical verdict |
| `calibration.py`, `priors.csv`, `calibration.txt` | how well the probabilities I wrote down before each block match the outcomes (Brier score, reliability table) |
| `power_analysis.py`, `power_analysis.txt` | power and minimum detectable effects of the seed-based designs |
| `compute_ledger.py` (writes `../COMPUTE_LEDGER.csv`), `cost_ledger_*.csv`, `occupancy_ledger_*.csv`, `*_summary_*.txt`, `gpu_use_check_*.txt` | the compute accounting: process time and device occupancy are kept as two ledgers, and the use of the shared GPUs was checked on the dates in the file names |
| `INVENTORY.md`, `inventory.csv`, `MANIFEST_SHA256.txt` | the inventory of every run directory and the SHA-256 of the result files and checkpoints of 2026-11-20 (the checkpoints are not in the repository) |
| `theory_files.sha256` | SHA-256 of the theory-prediction files that were computed before the runs they are compared with (checked by `check_hashes.py`) |
| `macro_audit_*.txt`, `number_index.json` | dated outputs of the number checks |

## Tests

`tests_*.py` test the scripts above on small fabricated trees. `python audit/run_tests.py` runs them together with the tests of `game/`.
