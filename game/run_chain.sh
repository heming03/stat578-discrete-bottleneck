#!/usr/bin/env bash
# Wait until the training of <run> (started by an earlier queue) has ended, then work through the arguments one after
# another: a job file (queue.sh runs it) or a script ending in .sh (run as it is).  queue.sh skips finished runs, so a job
# file may hold <run> alone (only its readouts are then still to do).
#     bash run_chain.sh <run> <jobs.txt | script.sh>...          (<run> "-" : do not wait)
cd "$(dirname "$0")"
RUN="${1:?usage: run_chain.sh <run|-> <job file | script.sh>...}"; shift
if [ "$RUN" != "-" ]; then
  while pgrep -u "$USER" -f "[t]rain_game.py .*runs/$RUN( |\$)" > /dev/null; do sleep 20; done
fi
for j in "$@"; do
  case "$j" in *.sh) bash "$j" ;; *) bash queue.sh "$j" ;; esac
done
