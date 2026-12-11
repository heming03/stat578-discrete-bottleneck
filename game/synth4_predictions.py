"""Predictions of the three single-purpose predictors on the grid of block E4, written before any E4 run.   python synth4_predictions.py > runs_core/synth4_predictions.json
For every (eps, contrast) cell: the information-only winner, the visibility-only winner (largest share of the pixel variance), the equal-weights data-level product's winner and its margin (largest / second
largest product), the pixel-variance shares; and for every eps the contrast c_50 at which the equal-weights product changes from the background to the colour (found on a fine grid)."""
import json

import numpy as np

import synth_data as S
import synth_visibility as V
from synth4_gate import CONTRASTS, EPS, info_of

out = {"world": "colour shared family of block E1 (shape, position, size, background eps 0.3), colour eps in EPS, V = 4", "eps": list(EPS), "contrasts": list(CONTRASTS), "cells": {}, "c50_equal_weights_product": {}}
fine = np.exp(np.linspace(np.log(0.6), np.log(0.03), 400))
for e in EPS:
    info = info_of(e)
    for c in CONTRASTS:
        sh = V.pixel_variance_shares(c)
        w, margin = V.predicted_winner(info, c)
        out["cells"]["eps%g c%g" % (e, c)] = {"information_only": max(S.FACTORS, key=lambda f: info[f]), "visibility_only": max(S.FACTORS, key=lambda f: sh[f]), "equal_weights_product": w, "margin": margin,
                                           "pixel_variance_shares": sh, "cross_view_information": info}
    prev = None
    c50 = None
    for c in fine:
        w = V.predicted_winner(info, float(c))[0]
        if w == "colour" and prev == "bg":
            c50 = float(c)
            break
        prev = w
    out["c50_equal_weights_product"]["%g" % e] = c50
print(json.dumps(out, indent=1))
