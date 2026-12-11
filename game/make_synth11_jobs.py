"""Job list of block E11 (written before its first run): `python make_synth11_jobs.py > jobs_s_e11.txt`.  One line per run: <run name> <train_synth_x.py arguments>.  The E8 recipe (V = 8, hard one-hot, balance
0.01) in the colour-shared world with the colour redrawn with probability eps in each view, from a random start or after the class pretraining of block E8 (both agents, 600 steps), seeds 100-104.  Seed by seed,
so that an interrupted queue leaves whole seeds.  70 runs."""
from synth11_gate import ARMS, EPS, SEEDS, name

PRE = {"none": "", "cb": " --pretrain class --pretrain_agents sender,receiver --pretrain_steps 600"}


def main():
    print("# Block E11 (2026-11-27): the price of readability.  train_synth_x.py, 70 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for eps in EPS:
            for arm in ARMS:
                print("%s --cond w6_colour_shared --eps colour=%s --bg_contrast 0.05 --mode discrete --vocab 8 --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d "
                      "--dyn_steps 50,100,200,300,600,1000,2500 --grad_steps 0,25,50,100,200,400%s" % (name(eps, arm, s), eps, s, PRE[arm]))


if __name__ == "__main__":
    main()
