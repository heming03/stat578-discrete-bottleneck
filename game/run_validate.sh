#!/usr/bin/env bash
# Verification of the utilisation interventions on established codes (validate_interventions.py), one job under the GPU lock with priority high; it does not start while the other project's CPU timing
# processes exist.  Marker "validate done" in run_validate.log.  Server only, exactly one visible GPU:   nohup bash run_validate.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
TIMING='run_idle\.sh|timing_idle_watch\.py|timing_idle_gate\.py|timing_simulation\.py|paper_support_timing\.py'
while ps -eo args= | grep -E "$TIMING" | grep -v grep > /dev/null; do echo "$(date)  waiting: CPU timing processes of the other project are running" >> run_validate.log; sleep 600; done
OMP_NUM_THREADS=4 GPU_PRIORITY=high bash gpu_lock.sh validate-interventions nice -n 19 python validate_interventions.py >> run_validate.log 2>&1 < /dev/null
echo "$(date)  validate done rc $?" >> run_validate.log
