"""Write jobs_s_e5.txt: the runs of block E5 (MECHANISM_EXPERIMENTS.md, "Block E5"): the class factor against competitors that are invisible or uninformative.   python make_synth5_jobs.py
World W5: shape eps 0 (the class factor, 2.585 bit of cross-view information), colour and position eps 1 (drawn separately: no cross-view information), size and background eps 0.3 (0.32 and 0.43 bit); V = 4 and 8;
the background at contrast c in {1, 0.1, 0.05, 0.03, 0.02, 0.01}; seeds 10-14 (new): 60 runs, names syn5_V<V>_c<contrast percent>_s<seed>.  Same recipe as block E1 (6,000 steps, the small CNN,
--emit argmax --tau 1 --balance 0.01 --balance_mode all)."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
CONTRASTS = (1.0, 0.1, 0.05, 0.03, 0.02, 0.01)
lines = ["# Block E5 (2026-11-21): the class factor perfectly shared, colour and position unshared (world W5), V = 4 and 8, background contrast 1 ... 0.01, seeds 10-14.",
         "# Pre-registered in MECHANISM_EXPERIMENTS.md before the first run.  Format: <name> <train_synth.py arguments>"]
for s in range(10, 15):
    for v in (8, 4):
        for c in CONTRASTS:
            lines.append("syn5_V%d_c%02d_s%d --cond w5_class_only --bg_contrast %s --mode discrete --vocab %d %s --seed %d" % (v, round(100 * c), s, c, v, RECIPE, s))
open("jobs_s_e5.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
