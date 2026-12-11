"""Write jobs_s_e6.txt: the runs of block E6 (MECHANISM_EXPERIMENTS.md, "Block E6"): the channel-by-augmentation interaction in a world where the class factor can be taken.   python make_synth6_jobs.py
Two worlds that differ in one thing, the sharing of the colour (the analogue of removing the colour augmentation): U = W5 (class factor shared, colour and position drawn separately in each view, size and background
eps 0.3), S = W5 with the colour copied into both views (condition w6_colour_shared).  Channels: one word of V = 4, 8, 16, 64 symbols (the recipe of block E1) and the continuous message; the background at contrast
0.05 (the class factor is takeable in W5 there: block E5) for every channel, and at contrast 1 (the class factor is not taken in either world) for V = 8 and the continuous message as a negative control.
Seeds 20-24 (new: blocks E1-E5 used 0-14, the pilot 100-104): 5 x [2 worlds x 5 channels at c = 0.05 + 2 worlds x 2 channels at c = 1] = 70 runs, names syn6_<u|s>_<V<V>|cont>_c<contrast percent>_s<seed>."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
COND = {"u": "w5_class_only", "s": "w6_colour_shared"}
lines = ["# Block E6 (2026-11-22): the channel-by-augmentation interaction in W5 (u: colour drawn separately in each view; s: colour copied), V = 4, 8, 16, 64 and the continuous message at background contrast 0.05,",
         "# V = 8 and the continuous message at contrast 1 (negative control), seeds 20-24.  Pre-registered in MECHANISM_EXPERIMENTS.md before the first run.  Format: <name> <train_synth.py arguments>"]
for s in range(20, 25):
    for c, chans in ((0.05, (8, 4, 16, 64, "cont")), (1.0, (8, "cont"))):
        for w in ("u", "s"):
            for ch in chans:
                if ch == "cont":
                    lines.append("syn6_%s_cont_c%02d_s%d --cond %s --bg_contrast %s --mode continuous --seed %d" % (w, round(100 * c), s, COND[w], c, s))
                else:
                    lines.append("syn6_%s_V%d_c%02d_s%d --cond %s --bg_contrast %s --mode discrete --vocab %d %s --seed %d" % (w, ch, round(100 * c), s, COND[w], c, ch, RECIPE, s))
open("jobs_s_e6.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
