"""Write jobs_s_e1.txt: the confirmatory runs of block E1 (MECHANISM_EXPERIMENTS.md).   python make_synth_jobs.py
Seeds 0-4 (0-2 for ResNet-18); the pilot seed 100 is never used.  Names are the ones synth_gate.py reads."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
VS = (4, 8, 16, 32, 64, 128, 256)
lines = ["# Block E1 (2026-11-21): the confirmatory runs of the synthetic factorised world; pre-registered in MECHANISM_EXPERIMENTS.md before the first of them ran.",
         "# CS = colour shared (eps_colour 0), CU = colour unshared (eps_colour 1), other factors eps 0.3; 6,000 steps unless noted; seeds 0-4 (ResNet-18: 0-2).  Format: <name> <train_synth.py arguments>"]
for s in range(5):
    for cond, flag in (("cs", "--cond colour_shared"), ("cu", "--cond colour_unshared")):
        for v in VS:
            lines.append("syn_%s_V%d_s%d %s --mode discrete --vocab %d %s --seed %d" % (cond, v, s, flag, v, RECIPE, s))
        lines.append("syn_%s_cont_s%d %s --mode continuous --seed %d" % (cond, s, flag, s))
for s in range(5):
    for d in ("0.2", "0.5", "0.8"):
        lines.append("syn_d%s_V8_s%d --cond colour_shared --colour_eps %s --mode discrete --vocab 8 %s --seed %d" % (d, s, d, RECIPE, s))
        lines.append("syn_d%s_cont_s%d --cond colour_shared --colour_eps %s --mode continuous --seed %d" % (d, s, d, s))
for s in range(5):
    for cond, flag in (("cs", "--cond colour_shared"), ("cu", "--cond colour_unshared")):
        lines.append("syn_%s_V8_long_s%d %s --mode discrete --vocab 8 %s --steps 18000 --seed %d" % (cond, s, flag, RECIPE, s))
for s in range(3):
    for cond, flag in (("cs", "--cond colour_shared"), ("cu", "--cond colour_unshared")):
        lines.append("rn_%s_V8_s%d %s --arch resnet18 --mode discrete --vocab 8 %s --seed %d" % (cond, s, flag, RECIPE, s))
        lines.append("rn_%s_cont_s%d %s --arch resnet18 --mode continuous --seed %d" % (cond, s, flag, s))
open("jobs_s_e1.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
