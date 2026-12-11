"""Job list of block E10b (written 2026-11-27, before the first run of the block): `python make_synth10b_jobs.py > jobs_s_e10b.txt`.  One line per run: <run name> <train_synth_r.py arguments>.
The cells and arms of synth10b_gate.ARM_CELLS with the recipe and the arm arguments of block E10, seeds 95-99; the order goes seed by seed, so that an interrupted queue leaves whole seeds.  65 runs."""
from make_synth10_jobs import COMMON, REVIVE
from synth10_gate import ARMS, COND
from synth10b_gate import ARM_CELLS, SEEDS, name


def main():
    print("# Block E10b (2026-11-27): is the class's share of the word the ceiling g of a competitor-keeping code?  train_synth_r.py; arms R, B, P as in E10; seeds 95-99; 65 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for arm in ("R", "B", "P"):
            for w, V in ARM_CELLS[arm]:
                print("%s %s%s" % (name(w, V, arm, s), COMMON % (COND[w], V, ARMS[arm]["balance"], s), REVIVE if arm == "R" else ""))


if __name__ == "__main__":
    main()
