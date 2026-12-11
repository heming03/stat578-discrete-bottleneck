#!/usr/bin/env bash
# The untrained backbones of seeds 0 and 1, read out on CIFAR-100 (the floor of the CIFAR-100 sweep).  Run after the data set
# is on disk (see README) and with exactly one visible GPU.     bash c100_floors.sh
set -uo pipefail
cd "$(dirname "$0")"
for seed in 0 1; do
  [ -f "runs/c100_floor_s$seed/readouts.json" ] && continue
  nice -n 19 python readouts.py --untrained --seed "$seed" --dataset cifar100 --out "runs/c100_floor_s$seed/readouts.json" < /dev/null
done
