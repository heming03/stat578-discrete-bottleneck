# Entry points.  `make help` lists them.  Everything here runs on a CPU from the saved results; no GPU, no network.
PYTHON ?= python3

.PHONY: help figure figures audit test paper clean

help:
	@echo "make figure    Figure 1 of the report, recomputed from the per-run files and compared with the stored one (seconds)"
	@echo "make figures   every figure of the report and its supplement, written to report/figs_core/ (about 40 s)"
	@echo "make audit     the independent recomputations of the headline numbers, the audit tables of the report and the theory checks (about a minute)"
	@echo "make test      the unit tests and the tests of every gate (about 5 minutes); tests that need torch or the Mini-Project 1 code are skipped if it is absent"
	@echo "make paper     rebuild report/paper/main.pdf and supplement.pdf (needs latexmk and a TeX Live)"
	@echo "make clean     remove reproduced/ and the LaTeX build files"

figure:
	PYTHON=$(PYTHON) bash reproduce_figures.sh key

figures:
	PYTHON=$(PYTHON) bash reproduce_figures.sh all

audit:
	bash audit/restore_xt_raw.sh
	$(PYTHON) audit/check_hashes.py
	$(PYTHON) audit/recompute_headlines.py
	$(PYTHON) audit/recompute_policy_contrast.py
	$(PYTHON) audit/recompute_rs_table.py
	$(PYTHON) audit/audit_dissociation.py
	$(PYTHON) audit/theory_verification.py
	$(PYTHON) audit/rule_ledger.py

test:
	$(PYTHON) audit/run_tests.py

paper:
	cd report/paper && latexmk -pdf main.tex && latexmk -pdf supplement.tex

clean:
	rm -rf reproduced
	cd report/paper && latexmk -c main.tex supplement.tex > /dev/null 2>&1 || true
