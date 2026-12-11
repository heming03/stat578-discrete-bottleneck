#!/usr/bin/env bash
# Tests of gpu_lock.sh with stub commands (no GPU, no training): the default priority follows the command, an explicit GPU_PRIORITY wins, a waiting high-priority job goes before a low-priority job
# that asked first, and the lock never has two holders.   bash tests_gpu_lock.sh      (Linux with flock; about 25 s; every file it writes is in a temporary folder)
# LOCK_SCRIPT=gpu_lock_new.sh bash tests_gpu_lock.sh   tests a candidate version before it replaces the live one.
set -u
cd "$(dirname "$0")"
S="${LOCK_SCRIPT:-gpu_lock.sh}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
export GPU_LOCKFILE="$T/l.lock" GPU_LOCK_LOG="$T/log.csv" GPU_HIGHFILE="$T/high" GPU_LASTHIGH="$T/last" GPU_GRACE=1
unset GPU_PRIORITY
fail=0
check () { if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "FAIL  $1: expected [$3], got [$2]"; fail=1; fi; }
field () { awk -F, -v l="$1" -v c="$2" '$1==l {print $c}' "$GPU_LOCK_LOG"; }          # 4 = acquired, 5 = released, 7 = priority

bash "$S" t_train echo nice -n 19 python train_game.py --epochs 1 > /dev/null;      check "train_game.py defaults to low"            "$(field t_train 7)" low
bash "$S" t_simclr echo python train_simclr.py --bits 7 > /dev/null;               check "train_simclr.py defaults to low"          "$(field t_simclr 7)" low
bash "$S" t_read echo nice python readouts.py --ckpt x > /dev/null;                check "readouts.py defaults to low"              "$(field t_read 7)" low
bash "$S" t_synth echo python train_synth_x.py --cond w6 > /dev/null;              check "train_synth_x.py defaults to high"        "$(field t_synth 7)" high
bash "$S" t_sread echo python synth_readouts.py > /dev/null;                       check "a name that only ends in readouts.py is high" "$(field t_sread 7)" high
GPU_PRIORITY=high bash "$S" t_o1 echo train_game.py > /dev/null;                   check "GPU_PRIORITY=high overrides the command"  "$(field t_o1 7)" high
GPU_PRIORITY=low bash "$S" t_o2 echo train_synth_x.py > /dev/null;                 check "GPU_PRIORITY=low overrides the command"  "$(field t_o2 7)" low
bash "$S" t_exit sh -c 'exit 3' > /dev/null; rc=$?;                                check "the exit code of the command is returned" "$rc" 3
check "the exit code is logged" "$(field t_exit 6)" 3

# ordering: a high holder runs; a low job (train_game.py) asks first, a high job (train_synth_x.py) asks later; the high job must run before the low one
( bash "$S" t_holder sleep 6 > /dev/null ) &
sleep 1
( bash "$S" t_low_first echo train_game.py > /dev/null ) &
sleep 1
( bash "$S" t_high_late echo train_synth_x.py > /dev/null ) &
wait
if [ "$(field t_high_late 4)" -le "$(field t_low_first 4)" ]; then echo "ok    a high job that asked later goes before a low job that asked first"; else echo "FAIL  the low job went first"; fail=1; fi
if [ "$(field t_low_first 4)" -ge "$(field t_holder 5)" ]; then echo "ok    the low job waited for the holder"; else echo "FAIL  the low job started while the holder was running"; fail=1; fi

# never two holders: acquired[i+1] >= released[i] for the jobs in order of acquisition
over=$(awk -F, 'NR>1 && $1!="label" {print $4","$5}' "$GPU_LOCK_LOG" | sort -n | awk -F, 'NR>1 && $1<prev {c++} {prev=$2} END {print c+0}')
check "no two jobs held the lock at the same time" "$over" 0
[ "$fail" = 0 ] && echo "ALL OK" || { echo "SOME TESTS FAILED"; exit 1; }
