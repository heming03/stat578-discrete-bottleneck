"""Job list of block E8 (written 2026-11-23, before the first run of the block): `python make_synth8_jobs.py > jobs_s_e8.txt`.  One line per run: <run name> <train_synth_x.py arguments>.
Worlds: s6 = w6_colour_shared (V = 8, 16, 64), st = w8_strict (V = 6, 16); initialisations of the backbones: none, cb (class, both agents), cs (class, Sender), cr (class, Receiver), kb (colour, both), ckb (class and colour, both).
Seeds 40-44; one seed at a time over all cells, so that a partial result is a complete comparison.  105 runs."""
CELLS = {("s6", 8): ("none", "cb", "cs", "cr", "kb", "ckb"), ("s6", 16): ("none", "cb", "cs", "cr", "kb", "ckb"), ("s6", 64): ("none", "cb", "ckb"),
         ("st", 6): ("none", "cb", "kb"), ("st", 16): ("none", "cb", "kb")}
COND = {"s6": "w6_colour_shared", "st": "w8_strict"}
PRE = {"none": "", "cb": " --pretrain class --pretrain_agents sender,receiver --pretrain_steps 600", "cs": " --pretrain class --pretrain_agents sender --pretrain_steps 600",
       "cr": " --pretrain class --pretrain_agents receiver --pretrain_steps 600", "kb": " --pretrain colour --pretrain_agents sender,receiver --pretrain_steps 600",
       "ckb": " --pretrain class,colour --pretrain_agents sender,receiver --pretrain_steps 600"}
SEEDS = range(40, 45)


def main():
    print("# Block E8 (2026-11-23): is accessibility a cause of what the word takes?  train_synth_x.py, seeds 40-44, 105 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for (w, V), inits in CELLS.items():
            for i in inits:
                print("syn8_%s_V%d_%s_s%d --cond %s --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d "
                      "--dyn_steps 50,100,200,300,600,1000,2500 --grad_steps 0,25,50,100,200,400%s" % (w, V, i, s, COND[w], V, s, PRE[i]))


if __name__ == "__main__":
    main()
