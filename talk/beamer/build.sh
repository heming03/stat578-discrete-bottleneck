#!/usr/bin/env bash
# Build the talk.   bash build.sh        (from anywhere)
#   talk.pdf             the slides, what the audience sees            -> ../talk_slides.pdf
#   talk_script.pdf      each slide with its speaker notes             -> ../talk_script.pdf
#   talk_presenter.pptx  slide pictures + speaker notes (presenter view in PowerPoint or Keynote)  -> ../talk_presenter.pptx
#   reading_script.txt   the spoken words only, plain text that can be copied and pasted               -> ../reading_script.txt
# Needs: pdflatex (TeX Live with beamer, montserrat, sourcesanspro), python3 with matplotlib and Pillow, pdftoppm.
# Nothing here trains or evaluates a model: the charts read ../../game/runs/analysis/results.csv, the pictures come from a local CIFAR-10 copy
# and from 23 ImageNet validation photos in ./imagenet (public repository EliSchwartz/imagenet-sample-images; not part of the git repository).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f cifar/c_horse48.png ]; then python3 -I make_images.py; fi       # CIFAR-10 pictures (our part): only when missing (needs CIFAR_DIR)
if [ ! -f inet/p_beagle.jpg ]; then python3 -I make_imagenet_images.py; fi # ImageNet photos (the paper part): only when missing (needs the 23 JPEGs in ./imagenet)
python3 -I make_beamer_figs.py
python3 -I gen_notes.py
for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error talk.tex > talk.log 2>&1 || { tail -30 talk.log; exit 1; }; done
python3 -I make_script.py
python3 -I make_presenter_pptx.py
python3 -I make_reading_script.py
rm -rf slides_png *.aux *.nav *.out *.snm *.toc *.log
cp talk.pdf ../talk_slides.pdf
cp talk_script.pdf ../talk_script.pdf
echo "done: ../talk_slides.pdf  ../talk_script.pdf  ../talk_presenter.pptx  ../reading_script.txt"
