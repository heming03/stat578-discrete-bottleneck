#!/usr/bin/env bash
set -euo pipefail
[[ ${CUDA_VISIBLE_DEVICES:-} = 2 ]]
export block=collision_pairs_v1
out="$block/results"
mkdir -p "$out"
exec 7>"$block/controller.lock"
flock -n 7 || { echo "controller already running"; exit 0; }
[[ ! -s "$out/verdict.json" ]] || { echo "gate done"; exit 0; }
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export GPU_PRIORITY=low CARD_POLL=20
if ! nvidia-smi --query-gpu=index --format=csv,noheader > /dev/null 2>&1; then
  export CARD_NVSMI="$PWD/cuda_smi_shim.py"
  export CARD_SHIM_LOG="$PWD/$block/card.log"
  echo "card: NVML unavailable, using CUDA memory-based guard"
fi

wait_timing() {
  while pgrep -u "$(id -u)" -f '(^|/| )([r]un_idle\.sh|[t]iming_idle_watch\.py|[t]iming_idle_gate\.py|[t]iming_simulation\.py|[p]aper_support_timing\.py)( |$)' >/dev/null; do
    echo "waiting for CPU timing work"
    sleep 600
  done
}
card_free() {
  [[ $(nice -n 19 python -B card_guard.py check) = 0 ]]
}
wait_card() {
  local free=0
  echo "card: waiting for three clear checks 600 seconds apart"
  while (( free < 3 )); do
    if card_free; then ((free+=1)); else free=0; fi
    echo "card: $free of 3 clear checks"
    if (( free < 3 )); then sleep 600; fi
  done
}
guarded() {
  card_free || return 75
  nice -n 19 python -B card_guard.py -- python -B "$block/extract_probe.py" "$@"
}
export -f card_free guarded
need_checks=1
for seed in 0 1 2 3 4; do
  for policy in full crop; do
    name="cb_V128_${policy}_b0.3_s${seed}"
    if [[ -s "$out/$name.npz" ]]; then continue; fi
    while :; do
      wait_timing
      if (( need_checks )) || ! card_free; then wait_card; fi
      wait_timing
      echo "evaluating $name"
      if bash gpu_lock.sh "$block:$name" bash -c 'guarded "$@"' _ "$policy" "$seed" "$out/$name.npz"; then
        need_checks=0
        break
      else
        rc=$?
        if [[ $rc != 75 ]]; then echo "evaluation FAILED ($rc) $name"; exit "$rc"; fi
        need_checks=1
      fi
    done
  done
done
pending="$out/verdict.$$.tmp.json"
nice -n 19 python -B "$block/pair_gate.py" "$out" runs_core/stability/audit_end.npz "$pending"
mv "$pending" "$out/verdict.json"
echo 'gate done'
