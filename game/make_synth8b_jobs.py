"""Job list of block E8b (written 2026-11-23, before the first run of the block, a follow-up of block E8): `python make_synth8b_jobs.py > jobs_s_e8b.txt`.  One line per run: <run name> <train_synth_x.py arguments>.
World s6 = w6_colour_shared at V = 8 and 16; the backbones of both agents are pretrained supervised on the position (pb), the size (sb) or both (psb) before the game (the control for 'any pretraining' that makes NEITHER the class
nor the colour fully readable; pretraining on a geometric factor erases the colour's readability and makes the class partly readable: see the registration).  Seeds 40-44 (the seeds of block E8, so that the cells pair with E8's cells).  30 runs."""
PRE = {"pb": "pos", "sb": "scale", "psb": "pos,scale"}
SEEDS = range(40, 45)


def main():
    print("# Block E8b (2026-11-23): the readability dose-response, a follow-up of block E8.  train_synth_x.py, seeds 40-44, 30 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for V in (8, 16):
            for i, f in PRE.items():
                print("syn8b_s6_V%d_%s_s%d --cond w6_colour_shared --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d "
                      "--dyn_steps 50,100,200,300,600,1000,2500 --grad_steps 0,25,50,100,200,400 --pretrain %s --pretrain_agents sender,receiver --pretrain_steps 600" % (V, i, s, V, s, f))


if __name__ == "__main__":
    main()
