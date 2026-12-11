"""Job list of block CU (written 2026-11-24, before the first run of the block): `python make_cu_jobs.py > jobs_cu.txt`.  One line per run: <run name> <train_game_curr.py arguments> (queue_curr.sh adds --epochs 100 --eval_every 5 --workers 10 --fast --resume).
FC = full augmentation for epochs 0-49 and crop-and-flip only for epochs 50-99; CF = the reverse; one word V = 128 (the hard recipe of the main sweep; seeds 0-4) and the continuous message (FC only; seeds 0-2).  13 runs of about 29 minutes."""
SW = 50


def main():
    print("# Block CU (2026-11-24): does the order of the augmentation policies matter for a narrow channel on CIFAR-10?  train_game_curr.py, 13 runs; registration in report/REPORT_NOTES.md")
    for s in range(5):
        print("cu_V128_FC_s%d --aug full --aug_to crop --aug_switch %d --mode discrete --vocab 128 --seed %d {RECIPE}" % (s, SW, s))
        print("cu_V128_CF_s%d --aug crop --aug_to full --aug_switch %d --mode discrete --vocab 128 --seed %d {RECIPE}" % (s, SW, s))
        if s < 3:
            print("cu_cont_FC_s%d --aug full --aug_to crop --aug_switch %d --mode continuous --seed %d" % (s, SW, s))


if __name__ == "__main__":
    main()
