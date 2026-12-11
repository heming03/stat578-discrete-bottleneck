"""Writes jobs_s_e14.txt (block E14): world d4c of block E12, arms B, R and P3 of synth14_gate.py, seeds 130-134, at 6,000 steps (the E12 command lines with new seeds) and at 12,000 steps
(the revival until step 9,000, the same fraction of training).        python make_synth14_jobs.py        (train_synth_u.py)
"""
import os

from synth14_gate import ARMS, LENGTHS, SEEDS, name

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "--cond w7_pos0_s --bg_contrast 0.05 --mode discrete --vocab 128 --emit argmax --tau 1 --balance %s --balance_mode all --seed %d --dyn_steps %s --grad_steps 0,50,200"
DYN = {6000: "100,300,1000,2500,4500,5000", 12000: "100,300,1000,2500,4500,5000,6000,9000,11000"}
UNTIL = {6000: 4500, 12000: 9000}
REVIVE = " --revive_every 100 --revive_until %d --revive_margin 0.5 --revive_noise 0.05 --revive_probe 1024"
BALANCE = {"B": "0.01", "R": "0.01", "P3": "0.3"}


def main():
    lines = ["# Block E14 (two fillings of the codebook, backbone against word, 6,000 and 12,000 steps); trainer train_synth_u.py; registration in MECHANISM_EXPERIMENTS.md"]
    for s in SEEDS:
        for T in LENGTHS:
            for arm in ARMS:
                extra = (REVIVE % UNTIL[T] if arm == "R" else "") + ("" if T == 6000 else " --steps %d" % T)
                lines.append("%s %s%s" % (name(T, arm, s), BASE % (BALANCE[arm], s, DYN[T]), extra))
    open(os.path.join(HERE, "jobs_s_e14.txt"), "w").write("\n".join(lines) + "\n")
    print("wrote jobs_s_e14.txt: %d runs" % (len(lines) - 1))


if __name__ == "__main__":
    main()
