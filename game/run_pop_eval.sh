#!/usr/bin/env bash
# Block C evaluation: population_eval.py for every population run and for the two independent triples (existing single pairs, seeds 0, 1, 2), writing
# runs_core/<name>_eval.json.  One process at a time, nice 19.
set -uo pipefail
cd "$(dirname "$0")"
NICE="${NICE:-nice -n 19}"; W="${WORKERS:-8}"
ev () {  # ev <out name> <ckpt...>
  local out="runs_core/$1_eval.json"; shift
  [ -f "$out" ] && return
  echo "$(date)  population_eval $out"
  $NICE python population_eval.py --ckpts "$@" --out "$out" --workers "$W" < /dev/null || echo "$(date)  $out FAILED"
}
for s in 0 1; do
  for pre in pop3 pop3_crop; do
    n="${pre}_V128_s$s"
    [ -f "runs/$n/agent2/game.pt" ] && ev "$n" runs/$n/agent0/game.pt runs/$n/agent1/game.pt runs/$n/agent2/game.pt
  done
done
ev indep_full runs/V128_s0/game.pt runs/V128_s1/game.pt runs/V128_s2/game.pt
ev indep_crop runs/crop_V128_s0/game.pt runs/crop_V128_s1/game.pt runs/crop_V128_s2/game.pt
echo "$(date)  population eval done"
