#!/usr/bin/env bash
# Block S (word-sensitivity profile): when block E has finished (the colour-only checkpoints exist), probe the 24 checkpoints of names_s1.txt with
# sensitivity_profile.py (run from the dev copy of the code, so that block F's staging of new files into this directory can never interfere; results
# are written here) and apply the pre-registered rules (sens_gate.py).  Server only.  GPU 3 only, nice 19, one process at a time.
set -uo pipefail
cd "$(dirname "$0")"
MAIN="$(pwd)"
until grep -qE "gate E done|FAILED|missing" chain_e1.log 2>/dev/null; do sleep 30; done
echo "$(date)  block S: sensitivity profiles"
while read -r name; do
  case "$name" in ""|\#*) continue ;; esac
  [ -f "runs_core/$name/sens.json" ] && continue
  [ -f "runs/$name/game.pt" ] || { echo "$(date)  $name: no checkpoint, skipped"; continue; }
  mkdir -p "runs_core/$name"
  echo "$(date)  sens $name"
  (cd ../../final_project_dev/game && nice -n 19 python sensitivity_profile.py --ckpt "$MAIN/runs/$name/game.pt" --out "$MAIN/runs_core/$name/sens.json" --workers 8 < /dev/null) || echo "$(date)  $name FAILED"
done < names_s1.txt
python sens_gate.py > runs_core/sens_report.txt 2>&1 && echo "$(date)  block S: gate S done" || echo "$(date)  block S: sens_gate.py FAILED"
