"""Tests of train_synth_r.py (CPU, a few minutes on one core; needs the server's torchvision because game.py imports it):  python tests_synth_r.py

1. --revive_every 0 is train_synth_x.py: the same logged losses and learning rates and the same final weights (evaluation stubbed out); an interval longer than the run (usage counted, no event) as well;
2. split_dead_symbols: one split cuts the donor (the largest probe cluster) in two, logit_new - logit_donor is 0 at the donor members' mean and at most the margin in size on every probe image (reached at one), so only
   images within the margin of the donor can change their symbol; the rows of the other symbols do not change; the same generator seed gives the same splits; several dead symbols are all revived; no split when the largest cluster has one member;
3. copy_symbol_state: the first moment of the new row, bias entry and embedding column is zero and the second moment is the donor's; every other entry is untouched;
4. a run with revival: events at the stated steps and none after --revive_until, symbols are revived, the training batches are the same latent states in the same order as without revival (the revival draws from
   its own generators), and the final weights differ.
"""
import json
import os
import tempfile

import torch

import synth_data as S
import train_synth_r as TR
import train_synth_x as TX
from game import Game
from tests_synth_x import BASE, read_metrics, run_main

torch.set_num_threads(1)


def weights(d):
    return torch.load(os.path.join(d, "game.pt"), map_location="cpu")["model"]


def test_regression():
    with tempfile.TemporaryDirectory() as t:
        a, b, c = os.path.join(t, "a"), os.path.join(t, "b"), os.path.join(t, "c")
        run_main(TX, BASE + ["--out", a, "--grad_steps", "0,50"])
        run_main(TR, BASE + ["--out", b, "--grad_steps", "0,50"])
        run_main(TR, BASE + ["--out", c, "--grad_steps", "0,50", "--revive_every", "1000"])
        ma = [r[:4] for r in read_metrics(a)]
        wa = weights(a)
        for d in (b, c):
            assert [r[:4] for r in read_metrics(d)] == ma, (read_metrics(d), ma)
            wd = weights(d)
            assert all(torch.equal(wa[k], wd[k]) for k in wa), d
        rb = json.load(open(os.path.join(b, "eval.json")))["revival"]
        rc = json.load(open(os.path.join(c, "eval.json")))["revival"]
        assert rb["every"] == 0 and rb["events"] == [] and rb["revived_total"] == 0 and rc["every"] == 1000 and rc["events"] == []
    print("1. --revive_every 0 (and an interval longer than the run) is train_synth_x.py: same losses and weights: ok")


def logits_of(h, w, b):
    return h @ w.T + b


def test_split():
    g = torch.Generator().manual_seed(1)
    n, d, V = 600, 16, 8
    centres = torch.rand(2, d, generator=g, dtype=torch.float64) * 3
    which = (torch.arange(n) >= 400).long()                             # cluster 0: 400 images, cluster 1: 200
    h = torch.clamp(centres[which] + 0.05 * torch.randn(n, d, generator=g, dtype=torch.float64), min=0)
    w = 0.01 * torch.randn(V, d, generator=g, dtype=torch.float64)
    b = -10 * torch.ones(V, dtype=torch.float64)
    mc0, mc1 = h[which == 0].mean(0), h[which == 1].mean(0)
    u = mc0 - mc1
    w[0], w[1] = 20 * u, -20 * u
    mid = 0.5 * (mc0 + mc1)
    b[0], b[1] = -20 * float(u @ mid), 20 * float(u @ mid)
    assign = logits_of(h, w, b).argmax(1)
    assert torch.equal(assign, which), "the construction must give two clean clusters"
    dead = torch.arange(2, V)
    # one split
    w1, b1 = w.clone(), b.clone()
    out = TR.split_dead_symbols(h, w1, b1, dead[:1], 0.5, torch.Generator().manual_seed(5))
    assert out == [(2, 0)], out                                            # the donor is the largest cluster
    a1 = logits_of(h, w1, b1).argmax(1)
    kept, moved = int((a1 == 0).sum()), int((a1 == 2).sum())
    assert kept > 0 and moved > 0 and kept + moved == 400 and int((a1 == 1).sum()) == 200, (kept, moved)
    mu = h[assign == 0].mean(0)
    assert abs(float((w1[2] - w1[0]) @ mu + b1[2] - b1[0])) < 1e-9
    diff = logits_of(h, w1, b1)
    diff = diff[:, 2] - diff[:, 0]
    assert abs(float(diff.abs().max()) - 0.5) < 1e-9, float(diff.abs().max())                      # bounded by the margin on every probe image
    # locality: with logit gaps between clusters smaller than a far image's distance, the new row still cannot take it unless it was within the margin of the donor
    wl, bl = w.clone() / 40, b.clone() / 40                                                    # gaps between the two clusters of about 6 logits instead of 240
    al = logits_of(h, wl, bl).argmax(1)
    assert torch.equal(al, which)
    wl2, bl2 = wl.clone(), bl.clone()
    TR.split_dead_symbols(h, wl2, bl2, dead[:1], 0.5, torch.Generator().manual_seed(5))
    al2 = logits_of(h, wl2, bl2).argmax(1)
    gap = logits_of(h, wl, bl)
    gap = gap.max(1).values - gap[:, 0]
    assert bool(((al2 != al) <= (gap <= 0.5)).all()), int(((al2 != al) & (gap > 0.5)).sum())
    others = [i for i in range(V) if i != 2]
    assert torch.equal(w1[others], w[others]) and torch.equal(b1[others], b[others])
    # determinism
    w2, b2 = w.clone(), b.clone()
    assert TR.split_dead_symbols(h, w2, b2, dead[:1], 0.5, torch.Generator().manual_seed(5)) == out and torch.equal(w2, w1) and torch.equal(b2, b1)
    # all dead symbols
    w3, b3 = w.clone(), b.clone()
    out3 = TR.split_dead_symbols(h, w3, b3, dead, 0.5, torch.Generator().manual_seed(6))
    assert len(out3) == 6 and sorted(v for v, _ in out3) == list(range(2, 8)), out3
    used = torch.unique(logits_of(h, w3, b3).argmax(1)).numel()
    assert used == 8, used
    # a largest cluster with one member cannot be split
    h1 = h[[0, 450]]
    w4, b4 = w.clone(), b.clone()
    assert TR.split_dead_symbols(h1, w4, b4, dead, 0.5, torch.Generator().manual_seed(7)) == [] and torch.equal(w4, w)
    print("2. split_dead_symbols: the largest cluster is cut at its mean with the stated margin, deterministic, all dead symbols revived, no split of a one-member cluster: ok")


def test_state():
    torch.manual_seed(0)
    model = Game("discrete", 8, 128, 1.0, 0.1, "argmax", 0.01, "all", arch="small")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    g = torch.Generator().manual_seed(2)
    for _ in range(3):
        f = S.state_to_factors(S.sample_states(32, "cpu", g, distinct=True))
        x1, x2, _, _ = S.two_views(f, dict(S.CONDITIONS["w6_colour_shared"]), g)
        loss, _ = model.loss(model.sender(x1), model.receiver(x2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    params = [(model.send_head.weight, 0), (model.send_head.bias, 0), (model.embed.weight, 1)]
    before = [{k: v.clone() for k, v in opt.state[p].items() if k.startswith("exp_avg")} for p, _ in params]
    TR.copy_symbol_state(opt, params, 5, 2)
    for (p, axis), old in zip(params, before):
        st = opt.state[p]
        assert float(st["exp_avg"].select(axis, 5).abs().sum()) == 0.0
        assert torch.equal(st["exp_avg_sq"].select(axis, 5), old["exp_avg_sq"].select(axis, 2))
        keep = [i for i in range(p.size(axis)) if i != 5]
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(st[key].index_select(axis, torch.tensor(keep)), old[key].index_select(axis, torch.tensor(keep))), key
    print("3. copy_symbol_state: first moment zeroed, second moment copied from the donor, nothing else touched: ok")


def test_revival_run():
    orig = S.sample_states
    seen = {}

    def spy_into(key):
        def spy(n, device, generator=None, distinct=True):
            out = orig(n, device, generator, distinct)
            if n == 128:
                seen.setdefault(key, []).append(out.clone())
            return out
        return spy

    args = ["--vocab", "64", "--grad_steps", ""]
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a"), os.path.join(t, "b")
        try:
            S.sample_states = spy_into("off")
            run_main(TR, BASE + args + ["--out", a])
            S.sample_states = spy_into("on")
            run_main(TR, BASE + args + ["--out", b, "--revive_every", "50", "--revive_until", "100", "--revive_probe", "256"])
        finally:
            S.sample_states = orig
        r = json.load(open(os.path.join(b, "eval.json")))["revival"]
        assert [e["step"] for e in r["events"]] == [50, 100] and r["until"] == 100, r
        assert r["revived_total"] >= 1 and all(0 <= e["revived"] <= e["dead"] <= 64 and e["used_in_training"] + e["dead"] == 64 for e in r["events"]), r
        assert len(seen["off"]) == len(seen["on"]) == 200 and all(torch.equal(x, y) for x, y in zip(seen["off"], seen["on"])), "the training batches differ"
        wa, wb = weights(a), weights(b)
        assert not all(torch.equal(wa[k], wb[k]) for k in wa)
        print("   events: %s" % r["events"])
    print("4. revival run: events at 50 and 100 only, same training batches as without revival, different weights: ok")


if __name__ == "__main__":
    test_regression()
    test_split()
    test_state()
    test_revival_run()
    print("all train_synth_r tests passed")
