# report/: the report

| what | where |
|---|---|
| the report, 13 pages: the text and the AI acknowledgment on pages 1 to 9, the references on page 10, a short appendix on pages 11 to 13 | [`paper/main.pdf`](paper/main.pdf), source [`paper/main.tex`](paper/main.tex) |
| the supplement, 33 pages: the same text with the complete experimental appendix (every block, the proofs) | [`paper/supplement.pdf`](paper/supplement.pdf), source [`paper/supplement.tex`](paper/supplement.tex) |
| the figures (a PDF that LaTeX includes and a PNG preview of each; 44 figures, 13 of them in the report and the supplement) | [`figs_core/`](figs_core/) |
| the pre-registration and the outcome of every block, in the order the work was done | [`REPORT_NOTES.md`](REPORT_NOTES.md) |
| earlier drafts, kept for the record | [`superseded/`](superseded/) |

Build with `make paper` from the repository root, or `cd paper && latexmk -pdf main.tex` (and `supplement.tex`). It needs a TeX Live with amsmath, amssymb, amsthm, graphicx, booktabs, microtype, xcolor, float, needspace, caption, hyperref and titlesec. The bibliography is `paper/bibliography.tex`; there is no `.bib` file.

## Where each table, figure and number of the report comes from

Nothing in a table or a figure is typed by hand: a script reads saved result files and writes it. Every number in the text is a macro, and `paper/numbers_final.tex` names the file that each of its macros comes from.

| in the report | file | made by | reads |
|---|---|---|---|
| Figure 1: the interaction by channel | `figs_core/fig_interaction.pdf` | `game/interaction_analysis.py`, then `game/make_core_figures.py interaction` (`bash reproduce_figures.sh key` runs both) | `game/runs/*/readouts.json`, `game/runs_core/` |
| Figure 2: the four restart curricula (block LG) | `figs_core/fig_lg_switch.pdf` | `game/make_lg_figure.py` | `game/runs_core/stability/lg_V128_*.json`, `game/runs/floor_s*` |
| Table 1: full augmentation against crop-and-flip | `paper/tab_audit_policy.tex` | `audit/audit_dissociation.py`; recomputed independently by `audit/recompute_policy_contrast.py` | `game/runs/*`, `game/runs_core/stability/*.npz` |
| Table 2: same-symbol pairs (block SSP) | `paper/tab_pairs.tex` | `experiments/same_symbol_pairs/write_paper_tables.py` | `experiments/same_symbol_pairs/results/` |
| Table 3: eight histories of the usage-balance weight | `paper/tab_audit_main.tex` | `audit/audit_dissociation.py` | as Table 1 |
| Table 4: the RS pilot (appendix) | `paper/tab_rs.tex` | `game/make_rs_table.py` from the verdict of `game/rs_gate.py`; recomputed from the raw per-run files by `audit/recompute_rs_table.py` | `game/runs_core/rs_verdict.json` |
| Table 5: block E14 (appendix) | `paper/tab_e14.tex` | `game/posthoc_e14.py` | the E14 runs in `game/runs_synth/` and the gate's files in `game/runs_core/` |
| the numbers in the text | `paper/numbers_final.tex` (typed, with the source named in each comment; checked by `audit/macro_audit.py`), `numbers_audit.tex` (`audit/audit_dissociation.py`), `numbers_pairs.tex` and `numbers_pairs_posthoc.tex` (`experiments/same_symbol_pairs/`) | | |
| the propositions of Section 4 | the proofs are in `paper/proofs_compact.tex` (report) and `paper/appendix.tex` (supplement) | `audit/theory_verification.py` re-checks the claims by enumeration and Monte-Carlo | |

The supplement adds these tables and figures; each is made by one script that reads saved results:

| tables | script | figures | script |
|---|---|---|---|
| `tab_audit.tex`, `tab_audit_diff_a/b.tex`, `tab_audit_seeds.tex` | `audit/audit_dissociation.py` | `fig_bm` | `game/make_bm_figure.py` |
| `tab_bt.tex`, `tab_bt_readouts.tex` | `game/posthoc_bt.py`, `game/posthoc_bt_readouts.py` | `fig_codebook_cifar` | `game/make_cb_figure.py` |
| `tab_bw.tex` | `game/posthoc_bw.py` | `fig_curriculum_restart` | `game/make_cub_figure.py` |
| `tab_cb_readouts.tex` | `game/posthoc_cb_readouts.py` | `fig_dose` | `game/make_dose_figure.py` |
| `tab_e12.tex` | `game/posthoc_e12.py` | `fig_synth_backbone_word` | `game/make_e14_figure.py` |
| `tab_lg.tex` | `game/posthoc_lg.py` | `fig_synth_ceiling` | `game/make_synth10b_figure.py` |
| `tab_st_curricula.tex`, `tab_st_pairs.tex` | `game/posthoc_st_summary.py` | `fig_synth_init` | `game/make_synth8_figure.py` |
| `tab_xt.tex` | `game/posthoc_xt.py` | `fig_synth_interaction` | `game/make_synth6_figure.py` |
| `tab_xu.tex` | `game/xu_table.py` | `fig_synth_price` | `game/make_synth11_figure.py` |
| | | `fig_synth_restart` | `game/make_synth9b_figure.py` |
| | | `fig_xt` | `game/make_xt_figure.py` |
