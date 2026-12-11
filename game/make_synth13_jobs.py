"""Writes jobs_s_e13.txt (block E13): the world with colour and size copied (w7_inv_s with the background at 0.3), V = 48 and 96, arms B (the recipe) and R (block E10's revival), seeds 120-124.
    python make_synth13_jobs.py        (train_synth_u.py; with --proto_init 0 it is train_synth_r.py)
"""
import os

from synth13_gate import ARMS, SEEDS, VS, name

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "--cond w7_inv_s --eps bg=0.3 --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d --dyn_steps 100,300,1000,2500,4500,5000 --grad_steps 0,50,200"
REVIVE = " --revive_every 100 --revive_until 4500 --revive_margin 0.5 --revive_noise 0.05 --revive_probe 1024"


def main():
    lines = ["# Block E13 (g on a held-out configuration of copied factors); trainer train_synth_u.py; registration in MECHANISM_EXPERIMENTS.md"]
    for s in SEEDS:
        for V in VS:
            for arm in ARMS:
                lines.append("%s %s%s" % (name(V, arm, s), BASE % (V, s), REVIVE if arm == "R" else ""))
    open(os.path.join(HERE, "jobs_s_e13.txt"), "w").write("\n".join(lines) + "\n")
    print("wrote jobs_s_e13.txt: %d runs" % (len(lines) - 1))


if __name__ == "__main__":
    main()
