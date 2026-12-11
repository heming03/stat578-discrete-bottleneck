"""Job list of block E7 (written 2026-11-23, before the first run of the block): `python make_synth7_jobs.py > jobs_s_e7.txt`.  One line per run: <run name> <train_synth_x.py arguments>.
Six S-type worlds (class and colour copied into both views; contrast 0.05; size/background eps 0.3 unless stated): d0 = `w6_colour_shared` (the position redrawn: the world S of block E6), d1/d2 = the position shared with
probability 0.2 / 0.5 of being kept (eps 0.8 / 0.5), d3 = eps 0.2 (pilot level p2), d4 = eps 0 (pilot level p0), inv = position redrawn, size and background copied without noise (information in factors that the
untrained backbone barely reads).  S runs on a common 1-bit grid of V (world-specific window, below); U twins (colour redrawn) at V = 256 for every world.  Seeds 60-64; one seed at a time over all cells.  230 runs."""
WORLDS = {"d0": ("w6_colour_shared", "w5_class_only", (16, 32, 64, 128, 256)),
          "d1": ("w7_pos8_s", "w7_pos8_u", (16, 32, 64, 128, 256, 512, 1024, 2048)),
          "d2": ("w7_pos5_s", "w7_pos5_u", (16, 32, 64, 128, 256, 512, 1024, 2048)),
          "d3": ("w7_pos2_s", "w7_pos2_u", (64, 128, 256, 512, 1024, 2048)),
          "d4": ("w7_pos0_s", "w7_pos0_u", (128, 256, 512, 1024, 2048)),
          "inv": ("w7_inv_s", "w7_inv_u", (16, 32, 64, 128, 256, 512, 1024, 2048))}
U_V = 256
SEEDS = range(60, 65)


def main():
    print("# Block E7 (2026-11-23): the capacity edge against accessible and inaccessible shared information.  train_synth_x.py, seeds 60-64, 230 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for w, (cs, cu, grid) in WORLDS.items():
            for V in grid:
                print("syn7_%s_s_V%d_s%d --cond %s --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d --dyn_steps 100,300,1000,2500 --grad_steps 0,50,200" % (w, V, s, cs, V, s))
            print("syn7_%s_u_V%d_s%d --cond %s --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d --dyn_steps 100,300,1000,2500 --grad_steps 0,50,200" % (w, U_V, s, cu, U_V, s))


if __name__ == "__main__":
    main()
