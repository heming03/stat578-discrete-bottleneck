# docs/: the research record

The notes behind the report: how each block was registered and judged, the theory and the statistics, and the audits. They were written while the work was running, so later notes correct earlier ones; the dated headings, [`research_audit.md`](research_audit.md) and [`audits/CLAIMS_AUDIT.md`](audits/CLAIMS_AUDIT.md) say where. The report is the finished account, and these files are the record.

| read | what it holds |
|---|---|
| [`../EXPERIMENT_REGISTRY.csv`](../EXPERIMENT_REGISTRY.csv), [`../report/REPORT_NOTES.md`](../report/REPORT_NOTES.md) | every block: question, registration date, decision rules, runs, seeds, GPU-hours, verdict; and the full pre-registration of each block, written before its first run, with the outcome |
| [`scientific_conclusions.md`](scientific_conclusions.md) | what each piece of evidence establishes and what it does not (CONFIRMED, SUPPORTED, DESCRIPTIVE, REFUTED) |
| [`THEORY_DERIVATIONS.md`](THEORY_DERIVATIONS.md), [`THEORY_NOTES.md`](THEORY_NOTES.md) | the finite-alphabet theory; every statement is labelled PROVED, VERIFIED NUMERICALLY, KNOWN RESULT or CONJECTURE |
| [`STATISTICAL_ANALYSIS.md`](STATISTICAL_ANALYSIS.md) | how the numbers are to be read: the seed as the unit of replication, exploratory against confirmatory seeds, intervals, power, the track record of the registered rules |
| [`MECHANISM_EXPERIMENTS.md`](MECHANISM_EXPERIMENTS.md) | the synthetic factorised world (blocks E1 to E13): the registration of each block and its result |
| [`final_research_protocol.md`](final_research_protocol.md) | the protocol the program followed, frozen on 2026-11-20 and updated since |
| [`research_audit.md`](research_audit.md) | the audits and corrections: what was found wrong, and how it was fixed |
| [`audits/`](audits/) | `CLAIMS_AUDIT.md` (every central statement of the manuscript checked against the code and the results), `LITERATURE_AUDIT.md` and `REFERENCES_CHECKED.md` (what each cited paper says, checked against the paper), `ATTRIBUTE_PROBES_AUDIT.md` (the nine-attribute analysis) |
| [`RETRAINING.md`](RETRAINING.md) | how to retrain, the job lists and queues, and the computing environment |

These notes were written in the working folder of the project. They mention scripts that ran on the GPU server, the script that exported the first version of this repository (it has been removed), and a few files of that folder that are not part of this repository: the running status notes (`NEXT_ACTIONS.md`, `PROGRESS_REPORT.md`, `REPORT_PLAN.md`) and the planning note `PLAN_v3_zh.md`.
