"""Job lists of block LG (the longitudinal block; written before its first run): `python make_lg_jobs.py` writes jobs_lg_curr.txt and jobs_lg_const.txt.

jobs_lg_curr.txt (train_game_curr2.py): the four restart curricula FFr, CCr, FCr, CFr (switch at epoch 50, learning rate restarted), one word of V = 128 with the recipe of the main sweep, NEW seeds 5-9.
jobs_lg_const.txt (train_game.py): the constant policies with the single cosine of the main sweep, FF and CC at the recipe's balance weight 0.01 (seeds 0-2: a replication of block CB's reference cells with the
current trainer and 6 data workers) and the full policy at balance 0.3 (seeds 0-2: does a filled codebook settle?).  Every run keeps the snapshots of SAVE (1-based epochs; the final model is game.pt).  Seed by
seed, so that an interrupted queue leaves whole seeds.  29 runs.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SAVE = "4,10,25,26,40,49,50,51,52,55,60,75,76,90,98,99"
CURR = (("FFr", "full", "full"), ("CCr", "crop", "crop"), ("FCr", "full", "crop"), ("CFr", "crop", "full"))
CURR_SEEDS = (5, 6, 7, 8, 9)
CONST_SEEDS = (0, 1, 2)


def curr_lines():
    for s in CURR_SEEDS:
        for lab, a, b in CURR:
            yield "lg_V128_%s_s%d --aug %s --aug_to %s --aug_switch 50 --lr_restart 1 --mode discrete --vocab 128 --seed %d {RECIPE} --save_epochs %s" % (lab, s, a, b, s, SAVE)


def const_lines():
    for s in CONST_SEEDS:
        for lab, aug, w in (("FF", "full", "0.01"), ("CC", "crop", "0.01"), ("full_b0.3", "full", "0.3")):
            yield "lg_V128_%s_s%d --aug %s --mode discrete --vocab 128 --seed %d --emit argmax --tau 1 --balance %s --balance_mode all --save_epochs %s" % (lab, s, aug, s, w, SAVE)


def main():
    for fname, head, lines in (("jobs_lg_curr.txt", "# Block LG (2026-11-28), restart curricula, seeds 5-9: train_game_curr2.py, 20 runs; registration in report/REPORT_NOTES.md", list(curr_lines())),
                               ("jobs_lg_const.txt", "# Block LG (2026-11-28), constant policies, seeds 0-2: train_game.py, 9 runs; registration in report/REPORT_NOTES.md", list(const_lines()))):
        open(os.path.join(HERE, fname), "w").write("\n".join([head] + lines) + "\n")
        print("%s: %d jobs" % (fname, len(lines)))


if __name__ == "__main__":
    main()
