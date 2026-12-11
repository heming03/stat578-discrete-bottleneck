"""Write jobs_s_e7p.txt: the PILOT of block E7 (MECHANISM_EXPERIMENTS.md, "Pilot for block E7"); it decides only the vocabulary grid and the levels of block E7 and tests no hypothesis.   python make_synth7p_jobs.py
Worlds: the pair of block E6 (u: colour drawn separately in each view, s: colour copied) with the position also shared in BOTH worlds, a visible shared competitor of the class factor:
p0 = position copied (3.17 bit of extra shared information; conditions w7_pos0_u / w7_pos0_s), p2 = each view redraws it with probability 0.2 (1.31 bit; w7_pos2_u / w7_pos2_s).
Channels: one word of V symbols (the recipe of block E1) and the continuous message, background contrast 0.05; p0: V = 8, 32, 128, 512, 2048; p2: V = 8, 32, 128, 512.  Pilot seeds 100 and 101 (never part of a judged analysis).
2 seeds x (2 worlds x 6 channels + 2 worlds x 5 channels) = 44 runs, names syn7p_<p0|p2>_<u|s>_<V<V>|cont>_c05_s<seed>."""
RECIPE = "--emit argmax --tau 1 --balance 0.01 --balance_mode all"
GRID = {"p0": (8, 32, 128, 512, 2048, "cont"), "p2": (8, 32, 128, 512, "cont")}
lines = ["# Pilot of block E7 (2026-11-23): the E6 pair (u: colour drawn separately; s: colour copied) with the position also shared in both worlds (p0: copied; p2: redrawn with probability 0.2 in each view),",
         "# one word of V symbols or the continuous message at background contrast 0.05, pilot seeds 100 and 101.  Decides the grid of block E7 only.  Format: <name> <train_synth.py arguments>"]
for s in (100, 101):
    for lvl, chans in GRID.items():
        for w in ("u", "s"):
            cond = "w7_pos%s_%s" % (lvl[1], w)
            for ch in chans:
                if ch == "cont":
                    lines.append("syn7p_%s_%s_cont_c05_s%d --cond %s --bg_contrast 0.05 --mode continuous --seed %d" % (lvl, w, s, cond, s))
                else:
                    lines.append("syn7p_%s_%s_V%d_c05_s%d --cond %s --bg_contrast 0.05 --mode discrete --vocab %d %s --seed %d" % (lvl, w, ch, s, cond, ch, RECIPE, s))
open("jobs_s_e7p.txt", "w").write("\n".join(lines) + "\n")
print(len(lines) - 2, "jobs")
