"""train_synth_y.py: train_synth_x.py with ONE extra option, --lr_restart 1 (block E9b; report/MECHANISM_EXPERIMENTS.md).

    python train_synth_y.py <every option of train_synth_x.py> [--lr_restart 1]

train_synth_x.py runs ONE learning-rate schedule (warm-up + cosine) over the TOTAL number of steps, so in a curriculum the second phase is trained at a lower learning rate than the first: with 3,000 + 3,000 steps the
schedule stands at 54% of its peak at the switch, at 27% 1,000 steps later, and the mean over the second phase is 25% of the first phase's mean (block E9, post hoc).  With --lr_restart 1 the schedule restarts at the start of
every phase: inside each phase the learning rate is warmed up linearly over --warmup steps and decays by a cosine to zero at the end of the phase, so every phase has the same learning-rate profile.
Nothing else changes: the training batches, the random streams, the pretraining, the resets and the evaluations are those of train_synth_x.py; with --lr_restart 0 (the default) this script IS train_synth_x.py
(tests_synth_y.py checks that the logged losses and the final weights agree).  The restart is implemented by replacing the module-level function lr_scale of train_synth_x, which is called in one place only, before
main() runs; the phase lengths are read from --phases.  A run writes lr_schedule.json (the flag, the phase boundaries and the learning-rate fractions at some steps); metrics.csv records the learning rate every 100 steps as always.
"""
import argparse
import json
import os
import sys

import train_synth_x as X
from train_synth import lr_scale as LR_GLOBAL


def phase_lengths(phases, steps):
    """The lengths of the phases of a --phases string ('cond:steps,cond:steps'), or one phase of --steps steps."""
    if not phases:
        return [int(steps)]
    return [int(part.split(":")[1]) for part in phases.split(",")]


def restart_schedule(lengths):
    """lr_scale(step, total, warmup) for steps 1..total where every phase restarts the warm-up + cosine schedule at its own start."""
    starts = [0]
    for n in lengths[:-1]:
        starts.append(starts[-1] + n)

    def lr_scale_restart(step, total, warmup):
        k = max(i for i, s in enumerate(starts) if step > s)
        return LR_GLOBAL(step - starts[k], lengths[k], warmup)

    return lr_scale_restart


def main():
    argv = sys.argv[1:]
    restart = 0
    if "--lr_restart" in argv:
        i = argv.index("--lr_restart")
        restart = int(argv[i + 1])
        assert restart in (0, 1), "--lr_restart is 0 or 1"
        del argv[i:i + 2]
    sys.argv = [sys.argv[0]] + argv
    q = argparse.ArgumentParser(add_help=False)
    q.add_argument("--phases", default="")
    q.add_argument("--steps", type=int, default=6000)
    q.add_argument("--warmup", type=int, default=300)
    q.add_argument("--out", required=True)
    known, _ = q.parse_known_args(argv)
    lengths = phase_lengths(known.phases, known.steps)
    total = sum(lengths)
    X.lr_scale = restart_schedule(lengths) if restart else LR_GLOBAL          # set in both cases: a second call in the same process (the tests) must not inherit the first call's schedule
    fn = X.lr_scale
    marks = sorted({1, known.warmup, lengths[0], lengths[0] + 1, lengths[0] + known.warmup, total} | {sum(lengths[:k]) + 1 for k in range(len(lengths))})
    os.makedirs(known.out, exist_ok=True)
    json.dump({"lr_restart": restart, "phases": lengths, "warmup": known.warmup, "lr_fraction_at_step": {str(s): fn(s, total, known.warmup) for s in marks if 1 <= s <= total}},
              open(os.path.join(known.out, "lr_schedule.json"), "w"), indent=1)
    X.main()


if __name__ == "__main__":
    main()
