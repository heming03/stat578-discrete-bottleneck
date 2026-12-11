"""Job list of block E9 (written 2026-11-23, before the first run of the block): `python make_synth9_jobs.py > jobs_s_e9.txt`.  One line per run: <run name> <train_synth_x.py arguments>.
Schedules of two phases of 3,000 steps (the learning-rate schedule runs over the 6,000 steps): SS, UU, US, SU (U = w5_class_only, S = w6_colour_shared); at V = 16 also US with a reset of one component at the
switch (rsend = the Sender's backbone and head, rheads = send_head + embedding + recv_head, rrecv = the Receiver's backbone + recv_head + embedding, rhead = the Sender's head only); V = 8: the four schedules.
Seeds 50-54; one seed at a time over all cells.  60 runs."""
PH = {"S": "w6_colour_shared", "U": "w5_class_only"}
RESET = {"rsend": "sender_backbone", "rheads": "heads", "rrecv": "receiver", "rhead": "send_head"}
CELLS = {16: [("SS", None), ("UU", None), ("US", None), ("SU", None), ("US", "rsend"), ("US", "rheads"), ("US", "rrecv"), ("US", "rhead")], 8: [("SS", None), ("UU", None), ("US", None), ("SU", None)]}
SEEDS = range(50, 55)


def main():
    print("# Block E9 (2026-11-23): is the early commitment reversible?  train_synth_x.py, seeds 50-54, 60 runs; registration in MECHANISM_EXPERIMENTS.md")
    for s in SEEDS:
        for V, cells in CELLS.items():
            for sched, rs in cells:
                name = "syn9_V%d_%s%s_s%d" % (V, sched, ("_" + rs) if rs else "", s)
                extra = (" --reset_at 3000 --reset %s" % RESET[rs]) if rs else ""
                print("%s --phases %s:3000,%s:3000 --bg_contrast 0.05 --mode discrete --vocab %d --emit argmax --tau 1 --balance 0.01 --balance_mode all --seed %d "
                      "--dyn_steps 50,100,300,1000,2500 --dyn_rel 100,300,600,1000,2000 --grad_steps 0,50,200,3000,3050,3200%s" % (name, PH[sched[0]], PH[sched[1]], V, s, extra))


if __name__ == "__main__":
    main()
