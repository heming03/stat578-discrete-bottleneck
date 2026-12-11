"""The job file of block BW (pre-registered in report/REPORT_NOTES.md): when does a late usage-balance push stop working?  One word of V = 128 with the recipe of the main sweep, the balance weight 0.01 until epoch P
and 0.3 from epoch P on (P = 10, 25, 50), full augmentation, seeds 0-4 (15 runs), and crop-and-flip with P = 25, seeds 0-2 (3 runs, descriptive): 18 runs, the seeds first so that a part is balanced.
    python make_bw_jobs.py > jobs_bw.txt"""
LINE = ("bw_V128_{pol}_p{p}_s{s} --aug {pol} --mode discrete --vocab 128 --emit argmax --tau 1 --balance 0.01 --balance_to 0.3 --balance_switch {p} --balance_mode all"
        " --save_epochs 10,25,50,75 --seed {s}")


def lines():
    out = []
    for s in range(5):
        out += [LINE.format(pol="full", p=p, s=s) for p in (10, 25, 50)]
        if s < 3:
            out.append(LINE.format(pol="crop", p=25, s=s))
    return out


if __name__ == "__main__":
    print("# block BW: 18 runs (train_game_bs.py, queue_bt_polite.sh)")
    print("\n".join(lines()))
