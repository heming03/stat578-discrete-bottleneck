"""Job list of block E10 (written 2026-11-26, before the first run of the block): `python make_synth10_jobs.py > jobs_s_e10.txt`.  One line per run: <run name> <train_synth_r.py arguments>.
Cells: the worlds d0 (w6_colour_shared) at V = 8, 16, 32 and d4 (w7_pos0_s) at V = 64, 128, 256 with the recipe of block E7; arms B (the recipe), R (the recipe plus the revival of unused symbols) and, at d4 V = 256
and d0 V = 16, P (balance 0.1, no revival).  Seeds 90-94, shared by the arms.  The order goes seed by seed, so that an interrupted queue leaves whole seeds.  70 runs."""
from synth10_gate import ARMS, CELLS, COND, P_CELLS, SEEDS, name

COMMON = "--cond %s --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance %s --balance_mode all --seed %d --dyn_steps 100,300,1000,2500,4500,5000 --grad_steps 0,50,200"
REVIVE = " --revive_every %d --revive_until %d --revive_margin %s --revive_noise %s --revive_probe %d" % tuple(ARMS["R"][k] for k in ("revive_every", "revive_until", "revive_margin", "revive_noise", "revive_probe"))


def main():
    print("# Block E10 (2026-11-26): does the used codebook decide when the class enters?  train_synth_r.py; arms B, R (revival), P (balance 0.1); seeds 90-94; 70 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for w, V in CELLS:
            for arm in ("B", "R"):
                print("%s %s%s" % (name(w, V, arm, s), COMMON % (COND[w], V, ARMS[arm]["balance"], s), REVIVE if arm == "R" else ""))
        for w, V in P_CELLS:
            print("%s %s" % (name(w, V, "P", s), COMMON % (COND[w], V, ARMS["P"]["balance"], s)))


if __name__ == "__main__":
    main()
