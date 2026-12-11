"""Second verification of the utilisation interventions, DESIGNED AFTER the first one (validate_interventions.py) had been read, and written before this one was run.  Server, one GPU.

Why a second one.  The first tested a single revival event and 200 steps of balance 0.3 on established codes: the revival raised utilisation at once and kept the code's structure, but in the d4 set about half
of the new symbols were dead again 200 steps later (its classification rule, which needed the 200-step continuation too, excludes the revival); balance 0.3 raised nothing within 200 steps (excluded); only the
prototype initialisation passed.  That result stays on record.  The training block does not use those short forms, however: it revives every 100 steps for most of training (block E10's rule) and uses the
balance weight from the first step.  This verification applies those forms to the same established codes, over a longer continuation.

Established codes and measures as in validate_interventions.py.  Continuations of 1,500 steps (fresh AdamW, learning rate 1.6e-4, the same batches, generator seed 4321), from each established code:
  C   weight 0.01
  Rp  weight 0.01 and the revival of block E10 every 100 steps during the first 1,000 steps (events at 100, ..., 1000; the usage counted from the training batches, as in training), then 500 steps without it
  Pl  weight 0.3
Measures at the end (and, for Rp, also just after the last event, step 1,000, described only).
Pass criteria (the same as the first verification, with the new continuations):
  (U) used(new) - used(C) >= 0.5 (V - used(C)) in at least 4 of the 5 codes of each set;
  (S) mean [H(old | new) - H(old | C)] / H(old) <= 0.10, and mean I(M; class) and mean I(M; b) of the new codes at most 0.10 bit below C's.
Classification: (U) and (S) in both sets -> 'utilisation-only' (in this form); (U) only -> 'utilisation with restructuring'; (U) failed in the d4 set -> the intervention does not enter the training block.
The prototype initialisation keeps its result of the first verification (it exists only at the start of a game).
"""
import argparse
import copy
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from game import require_one_gpu          # first: it puts Mini-Project 1 on the path (device.py)

import synth_data as S
import train_synth_u as TU
import validate_interventions as V1
from device import pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS, REVIVE_EVERY, REVIVE_UNTIL = 1500, 100, 1000


def continue_long(model, eps, device, balance, revive):
    m = copy.deepcopy(model)
    m.balance = balance
    opt = torch.optim.AdamW(m.parameters(), lr=V1.LR, weight_decay=V1.WD)
    g = torch.Generator(device=device).manual_seed(V1.BATCH_SEED)
    gen_dev = torch.Generator(device=device).manual_seed(777)
    gen_cpu = torch.Generator().manual_seed(778)
    usage = torch.zeros(m.vocab, dtype=torch.long)
    events, mid = [], None
    for step in range(1, STEPS + 1):
        m.train()
        f = S.state_to_factors(S.sample_states(128, device, g, distinct=True))
        x1, x2, _, _ = S.two_views(f, eps, g)
        h1 = m.sender(x1)
        loss, _ = m.loss(h1, m.receiver(x2))
        if revive:
            with torch.no_grad():
                usage += torch.bincount(m.send_head(h1).argmax(-1), minlength=m.vocab).cpu()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if revive and step % REVIVE_EVERY == 0 and step <= REVIVE_UNTIL:
            events.append(TU.revive_event(m, opt, usage, eps, device, gen_dev, gen_cpu, V1.REVIVE, step))
            usage.zero_()
            if step == REVIVE_UNTIL:
                mid = copy.deepcopy(m)
    m.eval()
    return m, mid, events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=HERE)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    device = pick_device(a.device)
    require_one_gpu(device)
    out = {"steps": STEPS, "revive_every": REVIVE_EVERY, "revive_until": REVIVE_UNTIL, "sets": {}}
    for set_name, names in V1.SETS.items():
        rows = []
        for name in names:
            model, args = V1.load(a.root, name, device)
            S.set_bg_contrast(args["bg_contrast"])
            eps = args["eps"]
            ref, old = V1.measure(model, eps, device)
            c_m, _, _ = continue_long(model, eps, device, 0.01, False)
            rp_m, rp_mid, ev = continue_long(model, eps, device, 0.01, True)
            pl_m, _, _ = continue_long(model, eps, device, 0.3, False)
            c, _ = V1.measure(c_m, eps, device, old)
            rp, _ = V1.measure(rp_m, eps, device, old)
            mid, _ = V1.measure(rp_mid, eps, device, old)
            pl, _ = V1.measure(pl_m, eps, device, old)
            rows.append({"run": name, "V": model.vocab, "established": ref, "C": c, "Rp": rp, "Rp_at_last_event": mid, "Pl": pl, "revived_total": int(sum(e["revived"] for e in ev))})
            print("%-24s used: old %d | C %d  Rp %d (at step %d: %d)  Pl %d" % (name, ref["used"], c["used"], rp["used"], REVIVE_UNTIL, mid["used"], pl["used"]), flush=True)
        out["sets"][set_name] = rows
    verdict = {}
    for iv in ("Rp", "Pl"):
        v = {}
        for set_name, rows in out["sets"].items():
            V = rows[0]["V"]
            u, each = V1.passes_u([(r["C"]["used"], r[iv]["used"]) for r in rows], V)
            dh = float(np.mean([r[iv]["h_old_given_new"] - r["C"]["h_old_given_new"] for r in rows]))
            dc = float(np.mean([r[iv]["I_class"] - r["C"]["I_class"] for r in rows]))
            db = float(np.mean([r[iv]["I_b"] - r["C"]["I_b"] for r in rows]))
            v[set_name] = {"U": bool(u), "U_each": [bool(x) for x in each], "S": bool(dh <= 0.10 and dc >= -0.10 and db >= -0.10), "d_h_old_given_new": dh, "d_I_class": dc, "d_I_b": db}
        verdict[iv] = v
        print(iv, {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk != "U_each"} for k, x in v.items()}, flush=True)
    out["verdict"] = verdict
    json.dump(out, open(os.path.join(a.root, "runs_core", "validate_interventions2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
