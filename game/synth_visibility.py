"""Data-level visibility of the five factors of the synthetic world: the share of the PIXEL variance of the clean images (over the 5,184 latent states) that lies between the values of a factor
(blocks E2 post hoc and E4).  It depends on the world and on the background contrast only: not on a network, a seed or a training run (synth_accessibility.py measures the network-level share of the untrained
Sender's features, which also depends on the seed and exaggerates the position).

    pixel_variance_shares(c)  ->  {factor: trace of the between-value covariance of the pixels / trace of the total covariance}
    predicted_winner(info, c) ->  the factor with the largest (cross-view information) x (pixel variance share), and the ratio of the largest product to the second largest
"""
import torch

import synth_data as S

_CACHE = {}


def pixel_variance_shares(c=1.0):
    key = round(float(c), 6)
    if key in _CACHE:
        return dict(_CACHE[key])
    f = S.state_to_factors(torch.arange(S.N_STATES))
    old = S.BG_CONTRAST
    S.set_bg_contrast(key)
    try:
        x = torch.cat([S.clean(f[i:i + 512]) for i in range(0, S.N_STATES, 512)]).reshape(S.N_STATES, -1).double()
    finally:
        S.set_bg_contrast(old)
    mu = x.mean(0)
    total = float(((x - mu) ** 2).sum())
    out = {}
    for j, name in enumerate(S.FACTORS):
        between = 0.0
        for v in range(S.SIZE_LIST[j]):
            m = f[:, j] == v
            between += int(m.sum()) * float(((x[m].mean(0) - mu) ** 2).sum())
        out[name] = between / total
    _CACHE[key] = out
    return dict(out)


def predicted_winner(info, c):
    """info: {factor: cross-view information in bits}; returns (winner, product of the winner / product of the runner-up)."""
    sh = pixel_variance_shares(c)
    scores = sorted(((info[f] * sh[f], f) for f in S.FACTORS), reverse=True)
    return scores[0][1], (scores[0][0] / scores[1][0] if scores[1][0] > 0 else float("inf"))
