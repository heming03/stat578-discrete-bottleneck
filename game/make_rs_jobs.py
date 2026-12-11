"""The job file of block RS (pilot; pre-registered in report/REPORT_NOTES.md): does a restart of the learning rate let the strong usage-balance weight reach symbols at epoch 50?  Per seed 0 and 1 (full augmentation,
V = 128, the recipe): a parent run that trains the recipe to epoch 50 and keeps its full state (model, Adam moments, random states, symbols in use), and four continuations of 50 epochs from that one state
(train_game_rs.py, --parent_load):  A1 weight 0.01, original schedule;  A2 weight 0.01, schedule restarted at epoch 50 (no new warm-up);  A3 weight 0.3 from epoch 50, original schedule;  A4 weight 0.3, restarted.
    python make_rs_jobs.py > jobs_rs.txt"""
BASE = "--aug full --mode discrete --vocab 128 --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed {s}"
PARENT = "rs_V128_full_E50_parent_s{s} " + BASE + " --parent_epoch 50 --stop_after_parent 1"
ARM = "rs_V128_full_E50_{arm}_s{s} " + BASE + " --parent_load runs/rs_V128_full_E50_parent_s{s}/parent_e50.pt --rs_log 1{extra}"
EXTRA = {"A1": "", "A2": " --lr_restart_at 50", "A3": " --balance_to 0.3 --balance_switch 50", "A4": " --balance_to 0.3 --balance_switch 50 --lr_restart_at 50"}


def lines():
    out = []
    for s in (0, 1):
        out.append(PARENT.format(s=s))
        out += [ARM.format(arm=a, s=s, extra=EXTRA[a]) for a in ("A1", "A2", "A3", "A4")]
    return out


if __name__ == "__main__":
    print("# block RS (pilot): 2 parents + 8 continuations (train_game_rs.py, queue_rs_polite.sh)")
    print("\n".join(lines()))
