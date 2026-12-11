"""Write jobs_s_e3.txt: the runs of block E3 (MECHANISM_EXPERIMENTS.md, "Block E3").   python make_synth3_jobs.py
 (A) the class factor perfectly shared (world W3: shape eps 0, colour eps 1, position, size, background eps 0.3), V = 4, 8, 16, 64, the background at its original contrast (c = 1) and at c = 0.05,
     seeds 0-4: 40 runs, names syn3_w3_V<V>_c100_s<seed>, syn3_w3_V<V>_c05_s<seed>
 (B) duration at V = 4 with the colour shared (the world of block E1): 18,000 and 54,000 steps, seeds 0-4: 10 runs, names syn3_cs_V4_t18k_s<seed>, syn3_cs_V4_t54k_s<seed>  (6,000 steps: block E1)
Same recipe as block E1 (the small CNN, --emit argmax --tau 1 --balance 0.01 --balance_mode all; the warm-up stays 300 steps, the cosine schedule spans the run; the long runs also evaluate the word at steps 6,000, 12,000, 18,000 and 36,000)."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
lines = ["# Block E3 (2026-11-21): (A) the class factor perfectly shared (world W3), V = 4, 8, 16, 64, background contrast c = 1 and 0.05, seeds 0-4; (B) duration at V = 4, colour shared, 18,000 and 54,000 steps, seeds 0-4.",
         "# Pre-registered in MECHANISM_EXPERIMENTS.md before the first run.  Format: <name> <train_synth.py arguments>"]
for s in range(5):
    for v in (4, 8, 16, 64):
        for tag, c in (("c100", 1.0), ("c05", 0.05)):
            lines.append("syn3_w3_V%d_%s_s%d --cond w3_class_shared --bg_contrast %s --mode discrete --vocab %d %s --seed %d" % (v, tag, s, c, v, RECIPE, s))
for s in range(5):
    for tag, steps in (("t18k", 18000), ("t54k", 54000)):
        lines.append("syn3_cs_V4_%s_s%d --cond colour_shared --mode discrete --vocab 4 %s --steps %d --dyn_steps 300,1000,2500,6000,12000,18000,36000 --seed %d" % (tag, s, RECIPE, steps, s))
open("jobs_s_e3.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
