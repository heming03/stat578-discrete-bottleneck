"""Tests of train_synth_x.py (CPU, a minute):  python tests_synth_x.py

1. with none of the new options the run is the run of train_synth.py: the same logged losses and the same final weights (evaluation stubbed out: only the training loop is compared);
2. a curriculum switches the sharing structure at the stated step, and the learning-rate schedule runs over the total number of steps;
3. guided initialisation raises the probe bits of the named factor and leaves the Sender and the Receiver with different weights;
4. a reset changes exactly the named components and clears their optimiser state;
5. the explained-share function: a factor that drives the gradient gets a share near one, an unrelated factor gets the chance level;
6. the gradient-signal record has the expected structure and ranges on a real (tiny) model.
"""
import copy
import json
import os
import sys
import tempfile

import numpy as np
import torch

import synth_data as S
import synth_eval as E
import train_synth as T0
import train_synth_x as TX
from game import Game

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def stub_evaluate(model, eps, device, full=True, n=0):
    z = {k: {"bits": 0.0, "acc": 0.0} for k in S.FACTORS}
    rec = {"sender": z, "receiver": z, "message": z, "erank_sender": 1.0, "erank_receiver": 1.0}
    if full:
        rec["game"] = {"acc": 0.0, "bits_128": 0.0}
    return rec


def run_main(module, argv):
    old_argv, old_eval = sys.argv, E.evaluate
    sys.argv = ["x"] + argv
    E.evaluate = stub_evaluate
    try:
        module.main()
    finally:
        sys.argv, E.evaluate = old_argv, old_eval


BASE = ["--cond", "w6_colour_shared", "--bg_contrast", "0.05", "--mode", "discrete", "--vocab", "8", "--emit", "argmax", "--tau", "1", "--balance", "0.01", "--balance_mode", "all",
        "--seed", "3", "--steps", "200", "--device", "cpu", "--dyn_steps", "100"]


def read_metrics(d):
    return [l.strip().split(",") for l in open(os.path.join(d, "metrics.csv"))][1:]


def test_regression():
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a"), os.path.join(t, "b")
        run_main(T0, BASE + ["--out", a])
        run_main(TX, BASE + ["--out", b, "--grad_steps", "0,50"])
        ma, mb = read_metrics(a), read_metrics(b)
        assert [r[1:4] for r in ma] == [r[1:4] for r in mb], (ma, mb)
        wa, wb = torch.load(os.path.join(a, "game.pt"))["model"], torch.load(os.path.join(b, "game.pt"))["model"]
        assert all(torch.equal(wa[k], wb[k]) for k in wa), "final weights differ"
    print("1. no options: the same losses and the same final weights as train_synth.py: ok")


def test_phases():
    seen = []
    orig = S.two_views

    def spy(f, eps, generator=None, jitter=S.JITTER, noise=S.PIXEL_NOISE):
        seen.append(eps["colour"])
        return orig(f, eps, generator, jitter, noise)

    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a"), os.path.join(t, "b")
        S.two_views = spy
        try:
            run_main(TX, [x for x in BASE if x not in ("--cond", "w6_colour_shared")] + ["--phases", "w5_class_only:100,w6_colour_shared:100", "--out", a, "--grad_steps", ""])
        finally:
            S.two_views = orig
        assert seen[:100] == [1.0] * 100 and seen[100:200] == [0.0] * 100, (seen[:3], seen[98:102])        # colour redrawn (u) for 100 steps, then copied (s)
        run_main(TX, BASE + ["--out", b, "--grad_steps", ""])
        la, lb = [r[3] for r in read_metrics(a)], [r[3] for r in read_metrics(b)]
        assert la == lb, (la, lb)                                                                       # the same learning rate at every logged step
        rec = json.load(open(os.path.join(a, "eval.json")))
        assert [p["cond"] for p in rec["phases"]] == ["w5_class_only", "w6_colour_shared"] and rec["eps"]["colour"] == 0.0
        assert any(d["step"] == 100 for d in rec["dynamics"])                                           # evaluated at the boundary
    print("2. phases switch at the stated step, the learning-rate schedule runs over the total, the boundary is evaluated: ok")


def test_pretrain():
    dev = "cpu"
    S.set_bg_contrast(0.05)
    torch.manual_seed(0)
    m = Game("discrete", 8, 128, 1.0, 0.1, "argmax", 0.01, "all", arch="small")
    floor = TX.probe_backbone(m.sender, dev, n=4000)
    eps = TX.phase_eps("w6_colour_shared", {})
    TX.pretrain_backbone(m.sender, ["shape"], 300, eps, dev, 99)
    TX.pretrain_backbone(m.receiver, ["shape"], 300, eps, dev, 1099)
    after = TX.probe_backbone(m.sender, dev, n=4000)
    assert after["shape"] > floor["shape"] + 1.0, (floor, after)
    assert not torch.equal(m.sender.fc[1].weight, m.receiver.fc[1].weight)
    print("3. pretraining on the class factor: class probe bits %.2f -> %.2f; the two backbones differ: ok" % (floor["shape"], after["shape"]))


def test_reset():
    torch.manual_seed(0)
    args = type("A", (), dict(mode="discrete", vocab=8, msg_dim=128, tau=1.0, temperature=0.1, emit="argmax", balance=0.01, balance_mode="all", quant="none", arch="small", seed=3))()
    m = Game("discrete", 8, 128, 1.0, 0.1, "argmax", 0.01, "all", arch="small")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.rand(16, 3, 32, 32)
    for _ in range(3):
        loss, _ = m.loss(m.sender(x), m.receiver(x))
        opt.zero_grad()
        loss.backward()
        opt.step()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    TX.reset_components(m, opt, TX.RESET_SETS["heads"], args, "cpu")
    changed = {n for n, p in m.named_parameters() if not torch.equal(p.detach(), before[n])}
    assert changed and all(n.split(".")[0] in ("send_head", "embed", "recv_head") for n in changed), changed
    assert {"send_head", "embed", "recv_head"} <= {n.split(".")[0] for n in changed}
    assert all(p not in opt.state for n, p in m.named_parameters() if n.split(".")[0] in ("send_head", "embed", "recv_head"))
    assert all(p in opt.state for n, p in m.named_parameters() if n.split(".")[0] in ("sender", "receiver"))
    print("4. reset 'heads': exactly the three head components changed, their optimiser state is cleared, the backbones are untouched: ok")


def test_explained_share():
    g = torch.Generator().manual_seed(0)
    n = 4096
    lab = torch.randint(0, 6, (n,), generator=g)
    other = torch.randint(0, 8, (n,), generator=g)
    W = torch.randn(6, 16, generator=g, dtype=torch.float64)
    gr = W[lab] + 0.05 * torch.randn(n, 16, generator=g, dtype=torch.float64)
    r1, c1, a1 = TX.explained_share(gr, lab, 6)
    r2, c2, a2 = TX.explained_share(gr, other, 8)
    assert r1 > 0.95 and abs(a2) < 0.01 and abs(c2 - 7 / (n - 1)) < 1e-12, (r1, r2, a2)
    print("5. explained share: driving factor %.3f, unrelated factor %.4f (chance %.4f, adjusted %.4f): ok" % (r1, r2, c2, a2))


def test_grad_signal():
    S.set_bg_contrast(0.05)
    torch.manual_seed(1)
    m = Game("discrete", 8, 128, 1.0, 0.1, "argmax", 0.01, "all", arch="small")
    eps = TX.phase_eps("w6_colour_shared", {})
    r = TX.grad_signal(m, eps, "cpu", 0, n_chunks=2)
    for side in ("sender", "receiver"):
        for f in S.FACTORS:
            assert 0 <= r[side][f]["rho"] <= 1 and r[side][f]["chance"] > 0
        assert r[side]["grad_norm"] > 0
    print("6. gradient signal on a tiny model: structure and ranges ok (sender shares %s)" % " ".join("%s %.3f" % (f, r["sender"][f]["rho"]) for f in S.FACTORS))


if __name__ == "__main__":
    test_explained_share()
    test_reset()
    test_pretrain()
    test_grad_signal()
    test_phases()
    test_regression()
    print("all synth-x tests passed")
