"""Writes jobs_s_e12.txt (block E12): the cells and arms of synth12_gate.py (which carries the arms that passed the verification on established codes), seeds 110-114.
    python make_synth12_jobs.py        (train_synth_u.py)
"""
import os

from synth12_gate import CELLS, SEEDS, arms_of, name

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD = {"d4c": "--cond w7_pos0_s", "d4x": "--cond w7_pos0_s --eps shape=1.0", "e60": "--cond w6_colour_shared --eps colour=0.6"}
BASE = "%s --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance %s --balance_mode all --seed %d --dyn_steps 100,300,1000,2500,4500,5000 --grad_steps 0,50,200"
REVIVE = " --revive_every 100 --revive_until 4500 --revive_margin 0.5 --revive_noise 0.05 --revive_probe 1024"
ARM = {"B": ("0.01", ""), "P1": ("0.1", ""), "P3": ("0.3", ""), "R": ("0.01", REVIVE), "I": ("0.01", " --proto_init 1")}


def main():
    lines = ["# Block E12 (does the way the codebook is filled change what the word and the backbone say about the class?); trainer train_synth_u.py; registration in MECHANISM_EXPERIMENTS.md"]
    for s in SEEDS:
        for cell, V in CELLS.items():
            for arm in arms_of(cell):
                bal, extra = ARM[arm]
                lines.append("%s %s%s" % (name(cell, arm, s), BASE % (WORLD[cell], V, bal, s), extra))
    open(os.path.join(HERE, "jobs_s_e12.txt"), "w").write("\n".join(lines) + "\n")
    print("wrote jobs_s_e12.txt: %d runs" % (len(lines) - 1))


if __name__ == "__main__":
    main()
