"""Block ST (protocol stability across checkpoints; analysis plan in report/REPORT_NOTES.md, written before any number of this script).  Runs where the checkpoints are (the compute machine).

    python stability_audit.py panel                                      # once: the fixed views of the 10,000 test images -> runs_core/stability/panel.pt
    python stability_audit.py run RUN --epochs 0,20,50,100,final          # per-checkpoint metrics and every checkpoint against the final one -> runs_core/stability/RUN.json
    python stability_audit.py floors NAME RUN RUN [RUN ...]               # the same statistics between the final checkpoints of different runs -> runs_core/stability/floors_NAME.json

Epoch 0 is the initial model, rebuilt from the run's seed exactly as train_game.py builds it.  --limit N (smoke tests only) uses the first N test images and 4N training images.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from game import Game, MP1_DATA, build_game, require_one_gpu, set_seed      # first: it puts the Mini-Project 1 modules on the path

import attr_lib as A
import cifar_data
import data                                    # Mini-Project 1
import stability_lib as SL
from device import pick_device
from metrics import effective_rank
from readouts import fit_linear, report, split, standardize
from train_game import load_test, load_train

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs_core", "stability")
K_VIEWS = 4
POLICIES = ("full", "crop")
ATTR_BINS = 5


def view_seed(policy, i, k):
    return int.from_bytes(hashlib.sha256(("st-view:%s:%d:%d" % (policy, i, k)).encode()).digest()[:4], "little")


def panel_path(limit):
    return os.path.join(OUT, "panel%s.pt" % ("_limit%d" % limit if limit else ""))


def make_panel(root, limit=0):
    os.makedirs(OUT, exist_ok=True)
    path = panel_path(limit)
    if os.path.exists(path):
        print("panel exists, not remade: %s" % os.path.basename(path))
        return
    torch.set_num_threads(1)
    cls = cifar_data.DATASETS["cifar10"][0]
    ds = cls(root, train=False, download=False, transform=None)
    n_images = limit or len(ds)
    views = {}
    for pol in POLICIES:
        tf = cifar_data.ssl_transform(pol)
        v = torch.empty(n_images, K_VIEWS, 3, 32, 32, dtype=torch.float16)
        t0 = time.time()
        for i in range(n_images):
            img, _ = ds[i]
            for k in range(K_VIEWS):
                s = view_seed(pol, i, k)
                torch.manual_seed(s)
                random.seed(s)
                np.random.seed(s)
                v[i, k] = tf(img).to(torch.float16)
        views[pol] = v
        print("views %s: %.0f s" % (pol, time.time() - t0), flush=True)
    sha = {pol: hashlib.sha256(views[pol].numpy().tobytes()).hexdigest() for pol in POLICIES}
    torch.save({"views": views, "k": K_VIEWS, "sha256": sha}, path)
    print("wrote %s; sha256 %s" % (os.path.basename(path), json.dumps(sha)))


def load_inputs(root, device, limit):
    panel = torch.load(panel_path(limit), map_location="cpu")
    x_test, y_test = load_test("cifar10", root, "cpu")
    x_train = load_train("cifar10", root)                              # the training images in their stored order (no shuffling)
    y_train = torch.as_tensor(cifar_data.DATASETS["cifar10"][0](root, train=True, download=False).targets)
    assert y_train.numel() == x_train.size(0)
    if limit:
        x_test, y_test = x_test[:limit], y_test[:limit]
        x_train, y_train = x_train[:4 * limit], y_train[:4 * limit]
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    pix = (x_test * std + mean).clamp(0, 1)
    attrs = A.pixel_attributes(pix, bins=ATTR_BINS)
    views = {p: panel["views"][p][:x_test.size(0)].to(device) for p in POLICIES}
    return dict(x_test=x_test.to(device), y_test=y_test.to(device), x_train=x_train.to(device), y_train=y_train.to(device),
                views=views, attrs={k: v for k, (v, _) in attrs.items()}, panel_sha=panel["sha256"])


def run_args(run_dir):
    return json.load(open(os.path.join(run_dir, "args.json")))


def load_model(run, epoch, device):
    d = os.path.join(HERE, "runs", run)
    a = run_args(d)
    if epoch == 0:                                                    # the initial model, built exactly as train_game.py builds it (same calls after the same seed)
        set_seed(a["seed"])
        m = Game(a["mode"], a["vocab"], a["msg_dim"], a["tau"], a["temperature"], a["emit"], a["balance"], a["balance_mode"], a["head"], a["quant"], a["n_symbols"],
                 a.get("bit_embed", "none"), a.get("views", "rgb"))
    else:
        p = os.path.join(d, "game.pt" if epoch == "final" else "game_e%d.pt" % epoch)
        ck = torch.load(p, map_location="cpu")
        m = build_game(ck["cfg"])
        m.load_state_dict(ck["model"])
    return m.to(device).eval(), a


@torch.no_grad()
def feats(net, x, bs=1000):
    return torch.cat([net(x[i:i + bs].float()) for i in range(0, x.size(0), bs)])


def game_acc(msg, z, n=128):
    """the trainer's clean-test game (train_game.evaluate): three fixed random partitions of the images into candidate sets of n"""
    gen = torch.Generator().manual_seed(1234)
    target = torch.arange(n, device=msg.device)
    hits = trials = 0
    for _ in range(3):
        perm = torch.randperm(msg.size(0), generator=gen).to(msg.device)
        for i in range(0, msg.size(0) - n + 1, n):
            idx = perm[i:i + n]
            hits += int(((msg[idx] @ z[idx].T).argmax(1) == target).sum())
            trials += n
    return hits / trials


def metrics_row(run, epoch, a):
    """metrics.csv row of the epoch the snapshot was taken after (snapshot game_e<E>.pt: after epoch index E-1)"""
    e = (a["epochs"] if epoch == "final" else epoch) - 1
    try:
        for r in csv.DictReader(open(os.path.join(HERE, "runs", run, "metrics.csv"))):
            if int(r["epoch"]) == e and r.get("test_acc") not in (None, ""):
                return {k: float(r[k]) for k in ("test_acc", "used", "exp_H") if r.get(k) not in (None, "")}
    except OSError:
        pass
    return {}


@torch.no_grad()
def one_checkpoint(run, epoch, inp, device):
    model, a = load_model(run, epoch, device)
    discrete = a["mode"] == "discrete"
    h = feats(model.sender, inp["x_test"])
    hr = feats(model.receiver, inp["x_test"])
    out = {"epoch": epoch, "mode": a["mode"], "vocab": a.get("vocab")}
    tensors = {"h": h.half().cpu()}
    hv = {p: torch.stack([feats(model.sender, inp["views"][p][:, k]) for k in range(K_VIEWS)], 1) for p in POLICIES}
    hrv1 = {p: feats(model.receiver, inp["views"][p][:, 1]) for p in POLICIES}
    z = F.normalize(model.recv_head(hr), dim=-1)
    msg = F.normalize(model.message(h, sample=False), dim=-1)
    out["game_acc"] = {"clean": game_acc(msg, z)}
    for p in POLICIES:
        out["game_acc"][p] = game_acc(F.normalize(model.message(hv[p][:, 0], sample=False), dim=-1), F.normalize(model.recv_head(hrv1[p]), dim=-1))
    if discrete:
        s = model.symbols(h).cpu().numpy()
        sv = {p: torch.stack([model.symbols(hv[p][:, k]) for k in range(K_VIEWS)], 1).cpu().numpy() for p in POLICIES}
        model.sender.to(memory_format=torch.channels_last)            # the trainer's evaluation ran in channels-last (--fast); the read-outs do not
        s_cl = model.symbols(feats(model.sender, inp["x_test"])).cpu().numpy()
        model.sender.to(memory_format=torch.contiguous_format)
        used = np.unique(s)
        out.update(used=int(used.size), entropy_bits=SL.entropy_bits(s), effective_vocabulary=SL.effective_vocabulary(s), memory_format_flip=float(np.mean(s_cl != s)),
                   used_channels_last=int(np.unique(s_cl).size))
        out["augmentation"] = {p: {"agree_with_reference": float(np.mean(sv[p] == s[:, None])), "view_pair_agreement": SL.pair_agreement(sv[p]), "view_ari": SL.ari(sv[p][:, 0], sv[p][:, 1])} for p in POLICIES}
        word, k_ = SL.relabel(s)
        word = torch.as_tensor(word)
        y = inp["y_test"].cpu()
        info = {"class": A.excess_mi_bits(word, y, k_, 10, n_perm=20, seed=0)}
        for name, lab in inp["attrs"].items():
            info[name] = A.excess_mi_bits(word, lab.cpu().long(), k_, ATTR_BINS, n_perm=20, seed=0)
        out["excess_mi_bits"] = info
        out["per_symbol"] = SL.per_symbol_class(s, y.numpy(), 10)
        E = F.normalize(model.embed.weight.detach(), dim=0)                      # column m: the embedding of symbol m
        used_t = torch.as_tensor(used, device=device)
        r_used = used_t[(z @ E[:, used_t]).argmax(1)].cpu().numpy()
        r_all = (z @ E).argmax(1).cpu().numpy()
        out["receiver"] = {"agree_in_use": float(np.mean(r_used == s)), "agree_all": float(np.mean(r_all == s)), "decoded_symbols_in_use": int(np.unique(r_used).size)}
        tensors.update(s=torch.as_tensor(s).short(), s_views={p: torch.as_tensor(sv[p]).short() for p in POLICIES}, r=torch.as_tensor(r_used).short())
    htr = feats(model.sender, inp["x_train"])
    seed = a["seed"]
    ia, iv = (t.to(device) for t in split(htr.size(0), seed, n_val=min(5000, htr.size(0) // 10)))
    with torch.enable_grad():
        xa, xv, xt = standardize(htr[ia], htr[iv], h)
        lin, wd = fit_linear(xa, inp["y_train"][ia], xv, inp["y_train"][iv], 10)
    with torch.no_grad():
        out["probe"] = {"linear_acc": report(lin(xt), inp["y_test"], 10)["acc"], "wd": wd}
    out["effective_rank"] = float(effective_rank(h)[0])
    out["total_variance"] = SL.total_variance(h.cpu())
    out["metrics_csv"] = metrics_row(run, epoch, a) if epoch != 0 else {}
    return out, tensors


def pairwise(ct, cT, mt, mT, device):
    """statistics between a checkpoint t and the reference checkpoint T (tensors of one_checkpoint)"""
    out = {}
    if "s" in ct and "s" in cT:
        a, b = ct["s"].numpy(), cT["s"].numpy()
        out.update(ari=SL.ari(a, b), vi_bits=SL.vi_bits(a, b), matched_agreement=SL.matched_agreement(a, b), literal_agreement=SL.literal_agreement(a, b),
                   receiver_ari=SL.ari(ct["r"].numpy(), cT["r"].numpy()), receiver_literal=SL.literal_agreement(ct["r"].numpy(), cT["r"].numpy()))
    ha, hb = ct["h"].to(device).float(), cT["h"].to(device).float()
    out["cka"] = SL.linear_cka(ha.cpu(), hb.cpu())
    out["knn10_overlap"] = SL.knn_overlap(SL.knn_indices(ha), SL.knn_indices(hb))
    k = mT.get("used") or 40
    km_T, km_T2 = SL.kmeans(hb, k, seed=0), SL.kmeans(hb, k, seed=1)
    km_t = SL.kmeans(ha, k, seed=0)
    out.update(kmeans_k=int(k), kmeans_ari=SL.ari(km_t, km_T), kmeans_retest_ari=SL.ari(km_T, km_T2))
    return out


def cmd_run(run, epochs, inp, device, tag):
    os.makedirs(os.path.join(OUT, run + tag), exist_ok=True)
    per, tens = {}, {}
    for e in epochs:
        t0 = time.time()
        m, t = one_checkpoint(run, e, inp, device)
        per[str(e)] = m
        tens[str(e)] = t
        torch.save(t, os.path.join(OUT, run + tag, "e%s.pt" % e))
        print("%s epoch %s done in %.0f s: game %.4f probe %.4f%s" % (run, e, time.time() - t0, m["game_acc"]["clean"], m["probe"]["linear_acc"], "  used %d" % m["used"] if "used" in m else ""), flush=True)
    last = str(epochs[-1])
    pw = {str(e): pairwise(tens[str(e)], tens[last], per[str(e)], per[last], device) for e in epochs[:-1]}
    checks = {}
    if epochs[-1] == "final":
        rd = json.load(open(os.path.join(HERE, "runs", run, "readouts.json"))) if os.path.exists(os.path.join(HERE, "runs", run, "readouts.json")) else None
        if rd and not tag:
            checks["probe_final_minus_readouts_points"] = 100 * (per[last]["probe"]["linear_acc"] - rd["sender"]["linear"]["acc"])
    for e in epochs:
        mc = per[str(e)]["metrics_csv"]
        if "test_acc" in mc and not tag:
            checks["game_clean_minus_metrics_e%s" % e] = per[str(e)]["game_acc"]["clean"] - mc["test_acc"]
            if "used" in mc and "used" in per[str(e)]:
                checks["used_channels_last_minus_metrics_e%s" % e] = per[str(e)]["used_channels_last"] - mc["used"]
    ok = all(abs(v) <= (0.3 if k.startswith("probe") else 0.005) for k, v in checks.items() if not k.startswith("used"))
    res = {"run": run, "epochs": [str(e) for e in epochs], "reference": last, "panel_sha256": inp["panel_sha"], "per_checkpoint": per, "to_reference": pw, "pipeline_checks": checks,
           "pipeline_ok": bool(ok) if checks else None}
    json.dump(res, open(os.path.join(OUT, run + tag + ".json"), "w"), indent=1)
    print("wrote %s.json; pipeline checks %s %s" % (run + tag, "OK" if ok else "FAILED", json.dumps({k: round(v, 4) for k, v in checks.items()})))


def cmd_floors(name, runs, device):
    loaded = {}
    for r in runs:
        res = json.load(open(os.path.join(OUT, r + ".json")))
        ref = res["reference"]
        loaded[r] = (torch.load(os.path.join(OUT, r, "e%s.pt" % ref), map_location="cpu"), res["per_checkpoint"][ref])
    pairs = []
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            ta, ma = loaded[a]
            tb, mb = loaded[b]
            k = int(round((ma.get("used", 40) + mb.get("used", 40)) / 2))
            p = pairwise(ta, tb, ma, dict(mb, used=k), device)
            pairs.append(dict(a=a, b=b, **p))
    json.dump({"name": name, "runs": runs, "pairs": pairs}, open(os.path.join(OUT, "floors_%s.json" % name), "w"), indent=1)
    print("wrote floors_%s.json (%d pairs)" % (name, len(pairs)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["panel", "run", "floors"])
    p.add_argument("names", nargs="*")
    p.add_argument("--epochs", default="final")
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=0, help="smoke tests only")
    args = p.parse_args()
    if args.cmd == "panel":
        make_panel(args.data, args.limit)
        return
    device = pick_device(args.device)
    require_one_gpu(device)
    if args.cmd == "floors":
        cmd_floors(args.names[0], args.names[1:], device)
        return
    inp = load_inputs(args.data, device, args.limit)
    epochs = [e if e == "final" else int(e) for e in args.epochs.split(",")]
    for run in args.names:
        cmd_run(run, epochs, inp, device, "_limit%d" % args.limit if args.limit else "")


if __name__ == "__main__":
    main()
