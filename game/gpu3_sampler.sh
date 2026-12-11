#!/usr/bin/env bash
# Samples the device-level state of GPU 3 every 30 s (utilisation, memory in use, number of compute processes) into gpu3_util.csv: an independent record of when the GPU was busy.  Monitoring only, no compute.
#     setsid nohup bash gpu3_sampler.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")"
[ -s gpu3_util.csv ] || echo "utc_epoch,util_pct,mem_used_mib,n_procs" > gpu3_util.csv
while true; do
  t=$(date -u +%s)
  u=$(nvidia-smi -i 3 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  n=$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  echo "$t,${u:-,},$n" >> gpu3_util.csv
  sleep 30
done
