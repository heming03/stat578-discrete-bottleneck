#!/usr/bin/env bash
# Does V=2048 use its vocabulary?  Hard straight-through with Gumbel noise collapsed onto 9 symbols in the pilot.
# Five recipes side by side; the processes share the one visible GPU.
#     EPOCHS=20 bash tune.sh      (needs exactly one visible GPU: set CUDA_VISIBLE_DEVICES=<index>)
set -euo pipefail
cd "$(dirname "$0")"
EPOCHS="${EPOCHS:-20}"
OUT="${OUT:-runs_tune}"
WORKERS="${WORKERS:-6}"
mkdir -p "$OUT"
COMMON="--mode discrete --vocab 2048 --epochs $EPOCHS --warmup 1 --eval_every 2 --workers $WORKERS --seed 0"

run () {   # run <name> <extra train_game.py arguments>
  local name="$1"; shift
  python train_game.py $COMMON "$@" --out "$OUT/$name" > "$OUT/$name.log" 2>&1 &
}
run sample_tau5                --emit sample  --tau 5
run argmax_tau1                --emit argmax  --tau 1
run argmax_tau1_bal0.1         --emit argmax  --tau 1 --balance 0.1
run argmax_tau1_bal0.01        --emit argmax  --tau 1 --balance 0.01
run relaxed_tau5               --emit relaxed --tau 5
wait
echo "tune done: python summarize.py $OUT"
