# Superseded drafts

Earlier versions of the report, kept for the record. Their claims and numbers are outdated. The report is [`../paper/main.pdf`](../paper/main.pdf), with the full experimental appendix in [`../paper/supplement.pdf`](../paper/supplement.pdf).

| what | where |
|---|---|
| the draft of 2026-11-11 to 2026-11-15, written before the project was reframed around what survives a discrete bottleneck | `report.tex`, `report.pdf` |
| its tables and the numbers quoted in its text, written by `make_tables.py` from `game/runs/analysis/results.csv` (made by `cd game && python analysis.py runs`; then `python make_tables.py` here) | `table_*.tex`, `numbers.tex`, `numbers.json`, `make_tables.py` |
| its figures | `figs/` |
| the printed output of `analysis.py runs` for that draft | `analysis_output.txt` |
| the sections of the 28-page manuscript of 2026-12-04, before the restructure of 2026-12-09 into the 11-page report and its supplement | `paper_2026-12-04/` |

The draft's tables, numbers and figures sit next to `report.tex` again, so `latexmk -pdf report.tex` builds it from this folder.
