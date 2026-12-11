"""Write jobs_dr1.txt: the dose-response runs of block DR (report/REPORT_NOTES.md, "Pre-registration, block DR").   python make_dose_jobs.py
New policies jit0.5, cs0.5, jit0.25, cs0.8, jit2 (queue order = priority) x {continuous, one word V = 128} x seeds 0-2, plus seed 2 of the existing 'color' (no-crop) cells.  About 28 minutes each."""
RECIPE = "{RECIPE}"
lines = ["# Block DR (2026-11-21): dose-response of the augmentation on CIFAR-10, the Sender linear probe of the continuous channel and of one word V = 128 (the recipe of the main sweep).",
         "# jit<s>: colour augmentation scaled by s (jit1 = full, jit0 = crop only); cs<m>: random resized crop restricted to scales m..1 (cs0.2 = full, cs1 = no crop = 'color').  Pre-registered before the first run."]
for pol in ("jit0.5", "cs0.5", "jit0.25", "cs0.8", "jit2"):
    for s in range(3):
        lines.append("dose_%s_cont_s%d --aug %s --mode continuous --seed %d" % (pol, s, pol, s))
        lines.append("dose_%s_V128_s%d --aug %s --mode discrete --vocab 128 --seed %d %s" % (pol, s, pol, s, RECIPE))
for ch, args in (("cont", "--mode continuous"), ("V128", "--mode discrete --vocab 128 %s" % RECIPE)):
    lines.append("color_%s_s2 --aug color %s --seed 2" % (ch, args))
open("jobs_dr1.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
