"""Write jobs_s_e2.txt: the runs of block E2 (MECHANISM_EXPERIMENTS.md, "Block E2").   python make_synth2_jobs.py
 (a) background-contrast dose-response: colour shared (E1's CS world), the four background patterns drawn at contrast c in {0.5, 0.25, 0.1, 0.05} of their original contrast, V = 4 and 8, seeds 0-4 (c = 1 is block E1: 
     runs syn_cs_V4_s*, syn_cs_V8_s*, not repeated): 40 runs, names syn2_cs_V<V>_c<percent>_s<seed>
 (b) a second world W2 (the four other factors redrawn with probability 0.5), colour shared or unshared, V = 4, 8, 16, 64, seeds 0-2: 24 runs, names syn2_w2cs_V<V>_s<seed>, syn2_w2cu_V<V>_s<seed>
Same recipe as block E1 (6,000 steps, the small CNN, --emit argmax --tau 1 --balance 0.01 --balance_mode all)."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
CONTRASTS = (0.5, 0.25, 0.1, 0.05)
lines = ["# Block E2 (2026-11-21): (a) the background-contrast dose-response (colour shared; c = 0.5, 0.25, 0.1, 0.05; V = 4, 8; seeds 0-4; c = 1 is block E1); (b) a second world W2 (the four other factors redrawn with probability 0.5),",
         "# colour shared or unshared, V = 4, 8, 16, 64, seeds 0-2.  6,000 steps, the small CNN, the recipe of block E1.  Pre-registered in MECHANISM_EXPERIMENTS.md before the first run.  Format: <name> <train_synth.py arguments>"]
for s in range(5):
    for c in CONTRASTS:
        for v in (4, 8):
            lines.append("syn2_cs_V%d_c%02d_s%d --cond colour_shared --bg_contrast %s --mode discrete --vocab %d %s --seed %d" % (v, round(100 * c), s, c, v, RECIPE, s))
for s in range(3):
    for tag, cond in (("w2cs", "w2_colour_shared"), ("w2cu", "w2_colour_unshared")):
        for v in (4, 8, 16, 64):
            lines.append("syn2_%s_V%d_s%d --cond %s --mode discrete --vocab %d %s --seed %d" % (tag, v, s, cond, v, RECIPE, s))
open("jobs_s_e2.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
