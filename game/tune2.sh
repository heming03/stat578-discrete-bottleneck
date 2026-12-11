#!/usr/bin/env bash
# Round 2 of the V=2048 recipe search.  Round 1 (tune.sh): Gumbel-sampled symbols collapse onto ~9 symbols; a noise-free
# argmax without balancing does too; balancing through the whole network (weight 0.01) spreads the symbols but
# drives the Sender's variance onto one direction.  Here the balance loss reaches only the per-symbol biases.
#     EPOCHS=20 bash tune2.sh      (needs exactly one visible GPU: set CUDA_VISIBLE_DEVICES=<index>)
set -euo pipefail
cd "$(dirname "$0")"
EPOCHS="${EPOCHS:-20}"
OUT="${OUT:-runs_tune2}"
WORKERS="${WORKERS:-6}"
mkdir -p "$OUT"
COMMON="--mode discrete --vocab 2048 --epochs $EPOCHS --warmup 1 --eval_every 2 --workers $WORKERS --seed 0"

run () {   # run <name> <extra train_game.py arguments>
  local name="$1"; shift
  python train_game.py $COMMON "$@" --out "$OUT/$name" > "$OUT/$name.log" 2>&1 &
}
run argmax_balbias1            --emit argmax --tau 1 --balance 1   --balance_mode bias
run argmax_balbias0.1          --emit argmax --tau 1 --balance 0.1 --balance_mode bias
run sample_balbias1            --emit sample --tau 5 --balance 1   --balance_mode bias
wait
echo "tune2 done: python summarize.py $OUT"
