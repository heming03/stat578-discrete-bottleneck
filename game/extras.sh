#!/usr/bin/env bash
# Extras after the core sweep (seed 0, same recipe and budget):
#   V2048_relaxed_s0     the Dessi-style relaxed channel at V = 2048: what the leak buys
#   V<v>_N32_s0          the N-shift: candidates decoupled from the batch (N = 32, batch still 128), V in {10, 32, 128, 512}
# Waits until the core sweep (sweep.sh, both phases) has printed its second "sweep done".
#     nohup bash extras.sh > extras.log 2>&1 &      (needs exactly one visible GPU)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-runs}"
EPOCHS="${EPOCHS:-100}"
WORKERS="${WORKERS:-10}"
FAST="${FAST:---fast}"
NICE="${NICE:-nice -n 19}"
RECIPE="$(cat "${RECIPE_FILE:-recipe.txt}")"
COMMON="--epochs $EPOCHS --eval_every 5 --workers $WORKERS $FAST"

run () {   # run <name> <train_game.py arguments>
  local name="$1"; shift
  if [ ! -f "$OUT/$name/game.pt" ]; then
    $NICE python train_game.py $COMMON --resume "$@" --out "$OUT/$name"
  fi
  if [ ! -f "$OUT/$name/readouts.json" ]; then
    $NICE python readouts.py --ckpt "$OUT/$name/game.pt" --workers "$WORKERS"
  fi
}

while [ "$(grep -c '^sweep done' sweep.log 2>/dev/null || true)" -lt 2 ]; do
  if grep -q Traceback sweep.log 2>/dev/null; then echo "$(date)  the core sweep crashed; extras not started"; exit 1; fi
  sleep 60
done
echo "$(date)  core sweep finished; extras: recipe=[$RECIPE]"
run V2048_relaxed_s0 --mode discrete --vocab 2048 --seed 0 --emit relaxed --tau 5
for v in 128 32 10 512; do
  run "V${v}_N32_s0" --mode discrete --vocab "$v" --seed 0 --n_cand 32 $RECIPE
done
echo "extras done: python summarize.py $OUT"
