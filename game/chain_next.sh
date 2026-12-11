#!/usr/bin/env bash
# The master chain after block F (2026-11-20): stage the tested code from the dev copy, then, one after the other on GPU 3 (nice 19, one run at a time):
#   L  the ladder from SimCLR to the game (jobs_l1.txt)            marker "gate L done"
#   X  heterogeneous parties, luminance against colour differences  marker "gate X done"
#   C  a population of 3 Senders and 3 Receivers (jobs_p1.txt)        marker "gate C done"
#   H  SimCLR with a 7-bit bottleneck (jobs_h1.txt)                  marker "gate H done"
#   G  the five-seed table (jobs_g1.txt)                             marker "gate G done"
# Every gate is a script applying the pre-registered rules (report/REPORT_NOTES.md), tested on fabricated results.  Server only.
set -uo pipefail
cd "$(dirname "$0")"
MARK() { echo "$(date)  $*"; }
while pgrep -f "chain_f.sh" > /dev/null; do sleep 60; done
MARK "master chain: block F has ended; staging the new code from the dev copy"
DEV="../../final_project_dev/game"
for f in game.py train_game.py train_simclr.py readouts.py attributes.py tests.py tests_ladder.py simclr_code_analysis.py cifar_data.py tagdata.py sensitivity_profile.py train_population.py population_eval.py tests_population.py; do cp "$DEV/$f" "./$f"; done
if CUDA_VISIBLE_DEVICES= python tests.py > tests_next.log 2>&1 && CUDA_VISIBLE_DEVICES= python tests_ladder.py >> tests_next.log 2>&1 && CUDA_VISIBLE_DEVICES= python tests_population.py >> tests_next.log 2>&1; then MARK "master chain: tests passed"; else MARK "master chain: tests FAILED (tests_next.log); stopping"; exit 1; fi
MARK "block L: queue jobs_l1.txt"
bash queue_simclr.sh jobs_l1.txt >> queue_l1.log 2>&1
python ladder_gate.py > runs_core/ladder_report.txt 2>&1 && MARK "block L: gate L done" || MARK "block L: ladder_gate.py FAILED"
MARK "block X: queue jobs_x1.txt"
bash queue.sh jobs_x1.txt >> queue_x1.log 2>&1
bash run_x_floors.sh >> x_floors.log 2>&1
bash run_core_eval.sh names_x1.txt >> core_eval_x1.log 2>&1
python het_gate.py > runs_core/het_report.txt 2>&1 && MARK "block X: gate X done" || MARK "block X: het_gate.py FAILED"
MARK "block C: queue jobs_p1.txt"
bash queue_pop.sh jobs_p1.txt >> queue_p1.log 2>&1
bash run_pop_eval.sh >> pop_eval.log 2>&1
python pop_gate.py > runs_core/pop_report.txt 2>&1 && MARK "block C: gate C done" || MARK "block C: pop_gate.py FAILED"
MARK "block H: queue jobs_h1.txt"
bash queue_simclr.sh jobs_h1.txt >> queue_h1.log 2>&1
bash run_simclr_eval.sh names_h1.txt >> simclr_eval_h1.log 2>&1
python simclr_gate.py > runs_core/simclr_report.txt 2>&1 && MARK "block H: gate H done" || MARK "block H: simclr_gate.py FAILED"
MARK "block G: queue jobs_g1.txt"
bash queue.sh jobs_g1.txt >> queue_g1.log 2>&1
bash run_core_eval.sh names_g1.txt >> core_eval_g1.log 2>&1
python interaction_analysis.py > runs_core/interaction_report_g1.txt 2>&1 && MARK "block G: five-seed tables done  gate G done" || MARK "block G: interaction_analysis.py FAILED"
