"""Verification of the utilisation interventions BEFORE any training with them (brief of 2026-11-27, priority 3: 'before training, verify that the intervention changes utilization without unintentionally
destroying an established code').  Criteria fixed before this script was first run; results in runs_core/validate_interventions.json.  Server, one GPU:  python validate_interventions.py

Established codes: block E10's d4 baselines with V = 128 (syn10_d4_V128_B_s90-94) and block E11's random-start codes at colour noise 0.6 with V = 8 (syn11_e60_none_s100-104).

Interventions
  R  revival: one event of block E10's rule (the symbols that no image of 100 training batches used are revived by cutting the largest probe clusters).
  P  usage-balance weight 0.3 instead of 0.01.
  C  (control) the original objective, weight 0.01.
  I  prototype initialisation (train_synth_u.py): at the start of a game (no established code exists there), on fresh models of seeds 90-94 (V = 128) and 100-104 (V = 8).
R is measured at once and again after 200 further training steps (RC: continuation of the revived model with weight 0.01); P and C are 200 further steps from the established code.  All continuations of a
checkpoint use a fresh AdamW (learning rate 1.6e-4, the run's rate at step 4,500, where block E10's last revival happens) and the same batches (generator seed 4321).  Measures on the 5,184 clean latent states
(exact): symbols used, perplexity, I(M; class), I(M; b) (the objective), H(old code | new code) / H(old code) (0 when the new code only refines the old one), adjusted Rand index with the established code; on
noisy views: game accuracy; the Sender's linear-probe class bits.

Pass criteria
  (U) utilisation: used(new) - used(ref) >= 0.5 (V - used(ref)) in at least 4 of the 5 codes of each set; ref = the established code for R at once, = C for P and RC.  For I: the same with ref = the default head
      on the same probe views (train-mode batch statistics), new = the prototype head.
  (S) structure kept: mean over the 5 codes of [H(old | new) - H(old | ref)] / H(old) <= 0.10 (H(old | old) = 0 for R at once), and mean I(M; class) and mean I(M; b) of the new codes at most 0.10 bit below ref's.
      Not applicable to I.
Classification (decided now): (U) and (S) for both sets -> a 'utilisation-only' intervention; (U) only -> 'utilisation with restructuring' (it may enter the training block, described as such);
(U) failed in the d4 set -> the intervention does not enter the training block.  The revival is classified by both its immediate measures (R) and its continuation (RC): each must pass.
"""
import argparse
import copy
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import torch

from game import Game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path (device.py)

import synth_data as S
import synth_eval as E
import synth_theory as T
import train_synth_u as TU
from device import pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"d4_V128": ["syn10_d4_V128_B_s%d" % s for s in range(90, 95)], "e60_V8": ["syn11_e60_none_s%d" % s for s in range(100, 105)]}
STEPS, LR, WD, BATCH_SEED = 200, 1.6e-4, 1e-2, 4321
REVIVE = SimpleNamespace(revive_probe=1024, revive_margin=0.5, revive_noise=0.05)


def entropy(labels):
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def cond_entropy_old_given_new(old, new):
    """H(old | new) in bits over the clean states (each state once)"""
    joint = old.astype(np.int64) * (int(new.max()) + 1) + new.astype(np.int64)
    return entropy(joint) - entropy(new)


def ari(a, b):
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    n = len(a)
    m = np.zeros((a.max() + 1, b.max() + 1), np.int64)
    np.add.at(m, (a, b), 1)
    comb = lambda x: x * (x - 1) / 2.0
    s_ij, s_a, s_b = comb(m).sum(), comb(m.sum(1)).sum(), comb(m.sum(0)).sum()
    exp = s_a * s_b / comb(n)
    mx = 0.5 * (s_a + s_b)
    return float((s_ij - exp) / (mx - exp)) if mx != exp else 1.0


def load(root, name, device):
    ck = torch.load(os.path.join(root, "runs_synth", name, "game.pt"), map_location=device, weights_only=False)
    c = ck["cfg"]
    model = Game(c["mode"], c["vocab"], c["msg_dim"], c["tau"], c["temperature"], c["emit"], c["balance"], c["balance_mode"], head=c.get("head", "linear"), quant=c.get("quant", "none"),
                 n_symbols=c.get("n_symbols", 1), bit_embed=c.get("bit_embed", "none"), views=c.get("views", "rgb"), arch=c["arch"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["args"]


def measure(model, eps, device, old=None):
    codes = TU.clean_codes(model, device).astype(np.int64)
    f = S.state_to_factors(torch.arange(S.N_STATES)).numpy()
    cls = f[:, S.FACTORS.index("shape")]
    p = np.bincount(codes) / len(codes)
    p = p[p > 0]
    Q = T.q_matrices(S.SIZE_LIST, T.effective_eps(eps))
    out = {"used": int(len(p)), "perplexity": float(2 ** -(p * np.log2(p)).sum()), "I_class": entropy(codes) + entropy(cls) - entropy(codes * 6 + cls),
           "I_b": float(T.evaluate_code(torch.as_tensor(codes), S.SIZE_LIST, Q, model.vocab)[1])}
    ev_f, ev_x = E.eval_set(device, n=6000)
    out["sender_class_bits"] = E.probe_all(E.features(model.sender, ev_x), ev_f)["shape"]["bits"]
    out["game_acc"] = E.game_stats(model, eps, device)["acc"]
    if old is not None:
        out["h_old_given_new"] = cond_entropy_old_given_new(old, codes) / max(entropy(old), 1e-12)
        out["ari_old"] = ari(old, codes)
    return out, codes


def continue_training(model, eps, device, balance):
    m = copy.deepcopy(model)
    m.balance = balance
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator(device=device).manual_seed(BATCH_SEED)
    for _ in range(STEPS):
        m.train()
        f = S.state_to_factors(S.sample_states(128, device, g, distinct=True))
        x1, x2, _, _ = S.two_views(f, eps, g)
        loss, _ = m.loss(m.sender(x1), m.receiver(x2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    m.eval()
    return m


def revive_once(model, eps, device):
    m = copy.deepcopy(model)
    probe = copy.deepcopy(model)          # the usage of 100 training batches, computed as in training (batch statistics), on a throw-away copy
    probe.train()
    g = torch.Generator(device=device).manual_seed(31337)
    usage = torch.zeros(model.vocab, dtype=torch.long)
    with torch.no_grad():
        for _ in range(100):
            f = S.state_to_factors(S.sample_states(128, device, g, distinct=True))
            x1, _, _, _ = S.two_views(f, eps, g)
            usage += torch.bincount(probe.send_head(probe.sender(x1)).argmax(-1), minlength=model.vocab).cpu()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)          # empty state: nothing to copy
    rec = TU.revive_event(m, opt, usage, eps, device, torch.Generator(device=device).manual_seed(777), torch.Generator().manual_seed(778), REVIVE, 0)
    m.eval()
    return m, rec


def prototype_probe(root, name, device):
    """The prototype head on a fresh model of the setting of the established run (same world, V, seed)."""
    _, args = load(root, name, device)
    set_seed(args["seed"])
    model = Game("discrete", args["vocab"], 128, 1.0, 0.1, "argmax", 0.01, "all", arch="small").to(device)
    return TU.proto_init(model, args["eps"], device, args["seed"], 1024, 25)


def passes_u(pairs, V):
    ok = [new - ref >= 0.5 * (V - ref) and V > ref for ref, new in pairs]
    return sum(ok) >= 4, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    device = pick_device(a.device)
    require_one_gpu(device)
    out = {"steps": STEPS, "lr": LR, "sets": {}}
    for set_name, names in SETS.items():
        rows = []
        for name in names:
            model, args = load(a.root, name, device)
            S.set_bg_contrast(args["bg_contrast"])
            eps = args["eps"]
            ref, old = measure(model, eps, device)
            mr, rrec = revive_once(model, eps, device)
            r0, _ = measure(mr, eps, device, old)
            c, _ = measure(continue_training(model, eps, device, 0.01), eps, device, old)
            pm, _ = measure(continue_training(model, eps, device, 0.3), eps, device, old)
            rc, _ = measure(continue_training(mr, eps, device, 0.01), eps, device, old)
            proto = prototype_probe(a.root, name, device)
            rows.append({"run": name, "V": model.vocab, "established": ref, "R": r0, "R_event": rrec, "C": c, "P": pm, "RC": rc, "proto": proto})
            print("%-24s used: old %d | R %d | C %d  P %d  RC %d | proto probe %d -> %d" % (name, ref["used"], r0["used"], c["used"], pm["used"], rc["used"], proto["used_before"], proto["used_after"]), flush=True)
        out["sets"][set_name] = rows
    verdict = {}
    for iv, refkey in (("R", "established"), ("P", "C"), ("RC", "C")):
        v = {}
        for set_name, rows in out["sets"].items():
            V = rows[0]["V"]
            u, each = passes_u([(r[refkey]["used"], r[iv]["used"]) for r in rows], V)
            h_ref = [0.0 if refkey == "established" else r[refkey]["h_old_given_new"] for r in rows]
            dh = float(np.mean([r[iv]["h_old_given_new"] - h for r, h in zip(rows, h_ref)]))
            dc = float(np.mean([r[iv]["I_class"] - r[refkey]["I_class"] for r in rows]))
            db = float(np.mean([r[iv]["I_b"] - r[refkey]["I_b"] for r in rows]))
            v[set_name] = {"U": bool(u), "U_each": [bool(x) for x in each], "S": bool(dh <= 0.10 and dc >= -0.10 and db >= -0.10), "d_h_old_given_new": dh, "d_I_class": dc, "d_I_b": db}
        verdict[iv] = v
    v = {}
    for set_name, rows in out["sets"].items():
        u, each = passes_u([(r["proto"]["used_before"], r["proto"]["used_after"]) for r in rows], rows[0]["V"])
        v[set_name] = {"U": bool(u), "U_each": [bool(x) for x in each]}
    verdict["I"] = v
    out["verdict"] = verdict
    for iv in ("R", "RC", "P", "I"):
        print(iv, {k: {kk: (vv if not isinstance(vv, float) else round(vv, 3)) for kk, vv in x.items() if kk != "U_each"} for k, x in verdict[iv].items()}, flush=True)
    os.makedirs(os.path.join(a.root, "runs_core"), exist_ok=True)
    json.dump(out, open(os.path.join(a.root, "runs_core", "validate_interventions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
