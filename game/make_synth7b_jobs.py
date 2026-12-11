"""Job list of block E7b (written 2026-11-24, before the first run of the block): `python make_synth7b_jobs.py > jobs_s_e7b.txt`.  One line per run: <run name> <train_synth_x.py arguments>.
The cells that block E7 lacked (its lower grid end was too high for the worlds whose class enters at a small V and its upper end too low for one seed of inv): the S worlds d0, d1, d2 at V = 4 and 8 and the world inv at
V = 4096 and 8192, with the arguments and the seeds (60-64) of block E7, under the same run names (syn7_<world>_s_V<V>_s<seed>), so that the cells join the 230 runs of E7.  40 runs."""
WORLDS = {"d0": ("w6_colour_shared", (4, 8)), "d1": ("w7_pos8_s", (4, 8)), "d2": ("w7_pos5_s", (4, 8)), "inv": ("w7_inv_s", (4096, 8192))}
SEEDS = range(60, 65)


def main():
    print("# Block E7b (2026-11-24): the cells that block E7 lacked (V = 4, 8 for d0, d1, d2; V = 4096, 8192 for inv).  train_synth_x.py, seeds 60-64, 40 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for w, (cs, grid) in WORLDS.items():
            for V in grid:
                print("syn7_%s_s_V%d_s%d --cond %s --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d --dyn_steps 100,300,1000,2500 --grad_steps 0,50,200" % (w, V, s, cs, V, s))


if __name__ == "__main__":
    main()
