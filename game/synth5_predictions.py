"""Pixel-level and information-only predictions on the grid of block E5, written before any E5 run.   python synth5_predictions.py > runs_core/synth5_predictions.json
For every contrast: the information-only winner (the class factor), the pixel-variance shares of the five factors, the pixel-level product's winner and margin (largest / second largest of cross-view information x
pixel share), and the contrast at which the pixel-level product would change from the background to the class factor (found on a fine grid; None if it never does above c = 0.002).  The network-level product (initial
feature-variance share of each seed's untrained Sender) needs the seeds' shares and is evaluated by the gate; its calibration on the pilot seeds 100-104 (MECHANISM_EXPERIMENTS.md, block E2) puts the change between
c = 0.05 (mostly the background) and c = 0.03 (the class factor)."""
import json

import numpy as np

import synth_data as S
import synth_visibility as V

CONTRASTS = (1.0, 0.1, 0.05, 0.03, 0.02, 0.01)
info = S.cross_view_information(S.CONDITIONS["w5_class_only"])
out = {"world": "w5_class_only: shape eps 0, colour 1, position 1, size 0.3, background 0.3", "cross_view_information": info, "cells": {}, "pixel_level_flip_to_class_factor": None}
for c in CONTRASTS:
    sh = V.pixel_variance_shares(c)
    w, margin = V.predicted_winner(info, c)
    out["cells"]["c%g" % c] = {"information_only": max(S.FACTORS, key=lambda f: info[f]), "pixel_level_product": w, "margin": margin, "pixel_variance_shares": sh}
prev = None
for c in np.exp(np.linspace(np.log(1.0), np.log(0.002), 300)):
    w = V.predicted_winner(info, float(c))[0]
    if w == "shape" and prev == "bg":
        out["pixel_level_flip_to_class_factor"] = float(c)
        break
    prev = w
print(json.dumps(out, indent=1))
