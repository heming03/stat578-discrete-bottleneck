"""Write jobs_s_e4.txt: the runs of block E4 (MECHANISM_EXPERIMENTS.md, "Block E4"): the exchange rate between the colour's information and the background's visibility.   python make_synth4_jobs.py
V = 4, the colour-shared family of block E1 (shape, position, size, background redrawn with probability 0.3) with the colour redrawn with probability eps in {0, 0.2, 0.4} (cross-view information 3.0, 1.22,
0.44 bit; the background carries 0.43 bit), the background drawn at contrast c in {0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05}, seeds 5-9 (new): 105 runs, names syn4_V4_e<eps percent>_c<contrast percent>_s<seed>.
Same recipe as block E1 (6,000 steps, the small CNN, --emit argmax --tau 1 --balance 0.01 --balance_mode all)."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
EPS = (0.0, 0.2, 0.4)
CONTRASTS = (0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
lines = ["# Block E4 (2026-11-21): the exchange rate between the colour's information (eps 0, 0.2, 0.4) and the background's visibility (contrast 0.5 ... 0.05), V = 4, seeds 5-9.",
         "# Pre-registered in MECHANISM_EXPERIMENTS.md before the first run.  Format: <name> <train_synth.py arguments>"]
for s in range(5, 10):
    for e in EPS:
        for c in CONTRASTS:
            lines.append("syn4_V4_e%02d_c%02d_s%d --cond colour_shared --colour_eps %s --bg_contrast %s --mode discrete --vocab 4 %s --seed %d" % (round(100 * e), round(100 * c), s, e, c, RECIPE, s))
open("jobs_s_e4.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
