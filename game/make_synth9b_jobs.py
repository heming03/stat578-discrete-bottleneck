"""Job list of block E9b (written 2026-11-24, before the first run of the block): `python make_synth9b_jobs.py > jobs_s_e9b.txt`.  One line per run: <run name> <train_synth_y.py arguments>.
The schedules of block E9 (two phases of 3,000 steps: SS, UU, US, SU; U = w5_class_only, S = w6_colour_shared; V = 16 and V = 8) with the learning-rate schedule RESTARTED at the start of the second phase
(--lr_restart 1: warm-up over 300 steps and a cosine to zero inside each phase, the same profile in both phases).  No resets.  Seeds 70-74 (new); one seed at a time over all cells.  40 runs."""
PH = {"S": "w6_colour_shared", "U": "w5_class_only"}
SCHEDS = ("SS", "UU", "US", "SU")
VS = (16, 8)
SEEDS = range(70, 75)


def main():
    print("# Block E9b (2026-11-24): is the early commitment still there when the second phase has the first phase's learning-rate profile?  train_synth_y.py --lr_restart 1, seeds 70-74, 40 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for V in VS:
            for sched in SCHEDS:
                name = "syn9b_V%d_%s_s%d" % (V, sched, s)
                print("%s --phases %s:3000,%s:3000 --lr_restart 1 --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d "
                      "--dyn_steps 50,100,300,1000,2500 --dyn_rel 100,300,600,1000,2000 --grad_steps 0,50,200,3000,3050,3200" % (name, PH[sched[0]], PH[sched[1]], V, s))


if __name__ == "__main__":
    main()
