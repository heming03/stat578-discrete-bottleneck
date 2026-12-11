"""The job file of block BT (pre-registered in report/REPORT_NOTES.md): one word of V = 128 with the recipe of the main sweep and a usage-balance weight that changes after the five warm-up epochs.
EP (early pulse): 0.3 for epochs 0-4, then 0.01.  LP (late pulse): 0.01 for epochs 0-4, then 0.3.  Full augmentation and crop-and-flip, seeds 0-4: 20 runs, the seeds first so that a part is balanced.
    python make_bt_jobs.py > jobs_bt.txt"""
ARMS = {"ep": ("0.3", "0.01"), "lp": ("0.01", "0.3")}
LINE = ("bt_V128_{pol}_{arm}_s{s} --aug {pol} --mode discrete --vocab 128 --emit argmax --tau 1 --balance {w0} --balance_to {w1} --balance_switch 5 --balance_mode all"
        " --save_epochs 5,10,25,50 --seed {s}")


def lines():
    return [LINE.format(pol=pol, arm=arm, s=s, w0=ARMS[arm][0], w1=ARMS[arm][1]) for s in range(5) for arm in ("ep", "lp") for pol in ("full", "crop")]


if __name__ == "__main__":
    print("# block BT: 20 runs (train_game_bs.py, queue_bt_polite.sh)")
    print("\n".join(lines()))
