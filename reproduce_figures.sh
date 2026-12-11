#!/usr/bin/env bash
# Rebuild the figures of the report from the saved result files (runs_core/*.json, runs/*/readouts.json, runs_synth/*/eval.json, runs_core/word_montage.npz):
# no GPU, no network, no checkpoints, no other repository.
#
#   bash reproduce_figures.sh key     Figure 1 of the report, the channel-by-augmentation interaction, recomputed from the per-run files (a few seconds).
#                                     Written to reproduced/; the recomputed summary and the figure are compared with the stored ones.
#   bash reproduce_figures.sh         every figure of the report and of its supplement (about 40 seconds), written to report/figs_core/
#   bash reproduce_figures.sh all     the same
#
# Needs python with numpy and matplotlib (scipy for some of the other figures).  Sixteen of the scripts (the synthetic worlds, the theory figure and a few more) also import
# torch (CPU only); without it they are skipped, with a note, and the rest is still built.  A block's figure is written only when every run of the block is present: otherwise its
# script says what is missing and writes nothing (FIG_PARTIAL=1 gives an interim look).  PYTHON=<interpreter> chooses the interpreter.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
mode="${1:-all}"
PY="${PYTHON:-$(command -v python3 || command -v python || true)}"
[ -n "$PY" ] || { echo "needs python (3.9 or later) with numpy and matplotlib"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
"$PY" -c "import numpy, matplotlib" 2>/dev/null || { echo "needs python with numpy and matplotlib:  pip install -r requirements.txt"; exit 1; }

case "$mode" in
  key)
    mkdir -p reproduced
    export CORE_SUMMARY="$ROOT/reproduced/core_summary.json" FIG_OUT="$ROOT/reproduced"
    echo "== recomputing the interaction summary from the per-run files (game/runs/*/readouts.json, game/runs_core/*)"
    (cd game && "$PY" interaction_analysis.py > "$ROOT/reproduced/interaction_analysis.txt")
    echo "== drawing Figure 1"
    (cd game && "$PY" make_core_figures.py interaction)
    echo
    status=0
    "$PY" audit/check_key_figure.py reproduced/core_summary.json game/runs_core/core_summary.json reproduced/fig_interaction.png report/figs_core/fig_interaction.png || status=$?
    echo
    echo "Figure 1 written to reproduced/fig_interaction.pdf and reproduced/fig_interaction.png (the one in the report is report/figs_core/fig_interaction.pdf)"
    exit $status
    ;;
  all) ;;
  *) echo "usage: bash reproduce_figures.sh [key|all]"; exit 2 ;;
esac

cd game
if "$PY" -c "import scipy" 2>/dev/null; then :; else echo "note: scipy is not installed; the figures that need it will stop with an error (pip install -r requirements.txt)"; fi
if "$PY" -c "import torch" 2>/dev/null; then :; else echo "note: torch is not installed; the figure scripts that import it are skipped (pip install -r requirements-full.txt)"; fi
for script in make_core_figures make_exchange_figure make_tag_figures make_ladder_figure make_bp_figure make_bc_figure make_het_figure make_toy_figure make_theory_figure make_synth_figures make_synth2_figures make_synth_commitment_figure make_synth3_figure make_synth45_figures make_dose_figure make_f1_figure make_opt_figure make_k100_figure make_ladder2_figure make_f2_figure make_synth6_figure make_synth8_figure make_synth8b_figure make_synth9_figure make_synth9b_figure make_synth7_figure make_cu_figure make_cub_figure make_cb_figure make_synth10_figure make_synth10b_figure make_synth11_figure make_e14_figure make_lg_figure make_xt_figure make_bm_figure; do
  echo "== $script"
  if out=$("$PY" "$script.py" 2>&1); then
    [ -z "$out" ] || echo "$out"
  elif grep -q "No module named 'torch'" <<< "$out"; then
    echo "   skipped: needs torch"
  else
    echo "$out"; exit 1
  fi
done
echo "figures written to ../report/figs_core/"
