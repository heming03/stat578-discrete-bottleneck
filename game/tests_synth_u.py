"""Tests of train_synth_u.py (CPU, a few minutes on one core; needs the server's torchvision because game.py imports it):  python tests_synth_u.py

1. with --proto_init 0 the run is the run of train_synth_r.py, without and with the revival: the same logged losses and learning rates, the same final weights and the same revival events (evaluation stubbed);
2. kmeans_pp recovers well separated clusters, is deterministic given its generator and uses every centre;
3. proto_init changes nothing but the Sender head (the backbones with their running statistics, the Receiver head and the symbol embedding are untouched), makes the head's argmax the nearest centre on the
   probe, uses every symbol there, and keeps the spread of the logits across symbols;
4. a run with --proto_init 1: the record is in eval.json, the head differs at the start, and the training views are the same latent states in the same order as without it (the batch generator is not touched);
   the utilisation trace has one entry per 100 steps and codes_dyn.npz one code per recorded step, each over the 5,184 clean states.
"""
import json
import os
import tempfile

import numpy as np
import torch

import synth_data as S
import train_synth_r as TR
import train_synth_u as TU
from game import Game
from tests_synth_x import BASE, read_metrics, run_main

torch.set_num_threads(1)


def weights(d):
    return torch.load(os.path.join(d, "game.pt"), map_location="cpu")["model"]


def same_run(a, b):
    assert [r[:4] for r in read_metrics(a)] == [r[:4] for r in read_metrics(b)], (read_metrics(a), read_metrics(b))
    wa, wb = weights(a), weights(b)
    assert set(wa) == set(wb) and all(torch.equal(wa[k], wb[k]) for k in wa), (a, b)


def test_regression():
    with tempfile.TemporaryDirectory() as t:
        for tag, extra in (("plain", []), ("revive", ["--revive_every", "50", "--revive_until", "150"])):
            a, b = os.path.join(t, "a_" + tag), os.path.join(t, "b_" + tag)
            run_main(TR, BASE + ["--out", a, "--grad_steps", "0,50"] + extra)
            run_main(TU, BASE + ["--out", b, "--grad_steps", "0,50"] + extra)
            same_run(a, b)
            ra, rb = (json.load(open(os.path.join(d, "eval.json")))["revival"] for d in (a, b))
            assert ra == rb, (ra, rb)
            if extra:
                assert ra["events"], "no revival event"
    print("1. --proto_init 0 is train_synth_r.py, without and with the revival: ok")


def test_kmeans():
    g = torch.Generator().manual_seed(3)
    centres = 10 * torch.eye(8, dtype=torch.float64)
    which = torch.arange(800) % 8
    h = centres[which] + 0.1 * torch.randn(800, 8, generator=g, dtype=torch.float64)
    c1, a1 = TU.kmeans_pp(h, 8, torch.Generator().manual_seed(4), 10)
    c2, a2 = TU.kmeans_pp(h, 8, torch.Generator().manual_seed(4), 10)
    assert torch.equal(c1, c2) and torch.equal(a1, a2)
    assert torch.unique(a1).numel() == 8
    for j in range(8):
        assert torch.unique(a1[which == j]).numel() == 1, j
    print("2. kmeans_pp: separated clusters recovered, deterministic, every centre used: ok")


def test_proto():
    torch.manual_seed(0)
    model = Game("discrete", 8, 128, 1.0, 0.1, "argmax", 0.01, "all", arch="small")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rec = TU.proto_init(model, dict(S.CONDITIONS["w6_colour_shared"]), "cpu", 5, 256, 10)
    after = model.state_dict()
    changed = sorted(k for k in before if not torch.equal(before[k], after[k]))
    assert changed == ["send_head.bias", "send_head.weight"], changed
    assert rec["used_after"] == 8 and rec["nearest_centre_agreement"] == 1.0, rec
    assert abs(rec["logit_std_after"] / rec["logit_std_before"] - 1) < 1e-4, rec
    print("3. proto_init: only the Sender head changes, argmax = nearest centre, all symbols used on the probe, logit spread kept (used before %d): ok" % rec["used_before"])


def test_run():
    seen = []
    orig = S.sample_states

    def spy(n, device, generator=None, distinct=True):
        out = orig(n, device, generator, distinct)
        if n == 128:
            seen.append(out.clone())
        return out

    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a"), os.path.join(t, "b")
        streams = []
        for d, extra in ((a, []), (b, ["--proto_init", "1"])):
            seen.clear()
            S.sample_states = spy
            try:
                run_main(TU, BASE + ["--out", d, "--grad_steps", "0"] + extra)
            finally:
                S.sample_states = orig
            streams.append(torch.stack(seen[:200]))
        assert torch.equal(streams[0], streams[1]), "the training batches differ"
        ea, eb = (json.load(open(os.path.join(d, "eval.json"))) for d in (a, b))
        assert ea["proto"] == {} and eb["proto"]["used_after"] == 8
        wa, wb = weights(a), weights(b)
        assert not torch.equal(wa["send_head.weight"], wb["send_head.weight"])
        for e in (ea, eb):
            assert [x["step"] for x in e["util_trace"]] == [100, 200], e["util_trace"]
            assert all(1 <= x["used"] <= 8 and 1 <= x["perplexity"] <= 8 + 1e-9 for x in e["util_trace"])
        z = np.load(os.path.join(b, "codes_dyn.npz"))
        assert sorted(z.files) == ["s0", "s100"] and all(z[k].shape == (S.N_STATES,) for k in z.files)
    print("4. a run with prototypes: record present, same training batches as without, utilisation trace and codes at the recorded steps: ok")


if __name__ == "__main__":
    test_regression()
    test_kmeans()
    test_proto()
    test_run()
    print("all train_synth_u tests passed")
