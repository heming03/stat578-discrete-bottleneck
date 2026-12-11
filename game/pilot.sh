#!/usr/bin/env bash
# Pilot: V=4, V=2048 and the continuous control for a few epochs, then the readouts, one process at a time.
# It calibrates the speed, shows whether V=4 leaves chance, and whether the readouts move together.
#     EPOCHS=10 bash pilot.sh        (needs exactly one visible GPU: set CUDA_VISIBLE_DEVICES=<index>)
set -euo pipefail
cd "$(dirname "$0")"
EPOCHS="${EPOCHS:-10}"
OUT="${OUT:-runs_pilot}"
WORKERS="${WORKERS:-8}"
COMMON="--epochs $EPOCHS --warmup 1 --eval_every 1 --workers $WORKERS --seed 0"

python readouts.py --untrained --vocab 4 --seed 0 --workers "$WORKERS" --out "$OUT/untrained_s0/readouts.json"
for V in 4 2048; do
  python train_game.py --mode discrete --vocab "$V" $COMMON --out "$OUT/V${V}_s0"
  python readouts.py --ckpt "$OUT/V${V}_s0/game.pt" --workers "$WORKERS"
done
python train_game.py --mode continuous $COMMON --out "$OUT/cont_s0"
python readouts.py --ckpt "$OUT/cont_s0/game.pt" --workers "$WORKERS"
echo "pilot done: python summarize.py $OUT"
