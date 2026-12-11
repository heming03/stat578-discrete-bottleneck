#!/usr/bin/env bash
# The core sweep: V in {2048, 512, 128, 32, 10, 4} and the continuous control, two seeds, each run followed by its
# readouts; plus the untrained backbones (the floor).  One run after another on the one visible GPU: sharing the GPU
# between processes gave no speed-up (5 processes took 5x as long per epoch).  Safe to relaunch: finished runs are
# skipped and an interrupted run resumes from its last checkpoint.
#
#   ONLY=controls  floors and the two continuous controls: they do not depend on the recipe, so they can start first
#   ONLY=discrete  the discrete runs, seed by seed (seed 0 of every V first); the recipe (how the symbol is produced
#                  in training, see game.Game) is read from $RECIPE_FILE, and the script waits until it exists
#   ONLY=all       both, controls first
#
#     ONLY=controls nohup bash sweep.sh > sweep_controls.log 2>&1 &
#     echo "--emit argmax --tau 1 --balance 1" > recipe.txt            # decided from the recipe runs
#     ONLY=discrete nohup bash sweep.sh > sweep_discrete.log 2>&1 &
#   (needs exactly one visible GPU: set CUDA_VISIBLE_DEVICES=<index>)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-runs}"
EPOCHS="${EPOCHS:-100}"
WORKERS="${WORKERS:-8}"
SEEDS="${SEEDS:-0 1}"
VOCABS="${VOCABS:-2048 512 128 32 10 4}"
ONLY="${ONLY:-all}"
RECIPE="${RECIPE:-}"
RECIPE_FILE="${RECIPE_FILE:-recipe.txt}"
FAST="${FAST:-}"                                       # FAST=--fast: bf16 + channels_last in training
NICE="${NICE:-nice -n 19}"                             # the box is shared: yield to everybody else's jobs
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

echo "$(date)  sweep: only=$ONLY out=$OUT epochs=$EPOCHS seeds=[$SEEDS] vocabs=[$VOCABS] fast=[$FAST]"
for seed in $SEEDS; do
  if [ ! -f "$OUT/floor_s$seed/readouts.json" ]; then
    $NICE python readouts.py --untrained --seed "$seed" --workers "$WORKERS" --out "$OUT/floor_s$seed/readouts.json"
  fi
done
if [ "$ONLY" != discrete ]; then
  for seed in $SEEDS; do
    run "cont_s$seed" --mode continuous --seed "$seed"
  done
  echo "$(date)  controls done"
fi
if [ "$ONLY" != controls ]; then
  while [ -z "$RECIPE" ]; do
    if [ -s "$RECIPE_FILE" ]; then RECIPE="$(cat "$RECIPE_FILE")"; else echo "$(date)  waiting for $RECIPE_FILE"; sleep 60; fi
  done
  echo "$(date)  recipe: $RECIPE"
  for seed in $SEEDS; do
    for v in $VOCABS; do
      run "V${v}_s$seed" --mode discrete --vocab "$v" --seed "$seed" $RECIPE
    done
    echo "$(date)  seed $seed done"
  done
fi
echo "sweep done: python summarize.py $OUT"
