"""Block S: the word-sensitivity profile.  What does the Sender's word (and its feature vector) change under, one intervention at a time?

    python sensitivity_profile.py --ckpt runs/<name>/game.pt [--out runs_core/<name>/sens.json]

Interventions on the first 5,000 clean test images (pixels in [0, 1], then normalised again): the colour family C (brightness x0.6 and x1.4,
contrast x0.6 and x1.4, saturation x0 and x1.8, hue +-0.1) and the geometry family G (horizontal flip, centre zoom, shift by 4 pixels, rotation by 15
degrees).  Measures per intervention: the word change rate (discrete channels), the relative feature change ||f(x') - f(x)|| / ||f(x) - f(x_other)||
of the 512-d Sender features (every channel), and the class accuracy of a linear probe that was fitted on clean training features and is applied to the
intervened test features.  Family values are means over the family.  The rules are in sens_gate.py (report/REPORT_NOTES.md, block S).
"""
import argparse
import json
import os

import torch
import torchvision.transforms.functional as TF

from game import MP1_DATA, build_game, require_one_gpu, set_seed          # first: it puts Mini-Project 1 on the path

import data
import readouts as R
from device import pick_device

N = 5000
COLOUR = {"bright0.6": lambda x: TF.adjust_brightness(x, 0.6), "bright1.4": lambda x: TF.adjust_brightness(x, 1.4),
          "contrast0.6": lambda x: TF.adjust_contrast(x, 0.6), "contrast1.4": lambda x: TF.adjust_contrast(x, 1.4),
          "sat0": lambda x: TF.adjust_saturation(x, 0.0), "sat1.8": lambda x: TF.adjust_saturation(x, 1.8),
          "hue+0.1": lambda x: TF.adjust_hue(x, 0.1), "hue-0.1": lambda x: TF.adjust_hue(x, -0.1)}
GEOM = {"flip": lambda x: torch.flip(x, dims=[3]),
        "zoom": lambda x: TF.resize(TF.center_crop(x, [24, 24]), [32, 32], antialias=True),
        "shift4": lambda x: TF.affine(x, angle=0.0, translate=[4, 0], scale=1.0, shear=[0.0, 0.0]),
        "rot15": lambda x: TF.affine(x, angle=15.0, translate=[0, 0], scale=1.0, shear=[0.0, 0.0])}


@torch.no_grad()
def encode(model, x, device, bs=1000):
    return torch.cat([model.sender(x[i:i + bs].to(device)) for i in range(0, x.size(0), bs)]).float()


@torch.no_grad()
def words(model, h):
    return model.symbols(h) if model.mode == "discrete" and model.n_symbols == 1 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--data", default=MP1_DATA)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = pick_device(args.device)
    require_one_gpu(device)
    ck = torch.load(args.ckpt, map_location=device)
    set_seed(ck["args"]["seed"])
    model = build_game(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    mean = torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1)
    feats = R.extract(model, device, args.data, args.workers, "cifar10")
    tr, te = feats["train"], feats["test"]
    # clean test images (normalised) = the first N of the test set, in the order of the data set
    import cifar_data
    _, test = cifar_data.get_eval_datasets("cifar10", args.data)
    x0 = torch.stack([test[i][0] for i in range(N)])
    y0 = te["y"][:N].cpu()
    pix = x0 * std + mean
    h0 = encode(model, x0, device)
    w0 = words(model, h0)
    g = torch.Generator().manual_seed(7)
    other = torch.randperm(N, generator=g)
    norm = (h0 - h0[other.to(device)]).norm(dim=1).mean().item()
    # a probe fitted on the clean training features only
    ia, iv = (t.to(device) for t in R.split(tr["sender"].size(0), ck["args"]["seed"], n_val=5000))
    ftr, ytr = tr["sender"].float(), tr["y"]
    mu, sd = ftr[ia].mean(0), ftr[ia].std(0) + 1e-6
    lin, _ = R.fit_linear((ftr[ia] - mu) / sd, ytr[ia], (ftr[iv] - mu) / sd, ytr[iv], 10)
    with torch.no_grad():
        acc = lambda h: (lin((h - mu) / sd).argmax(1).cpu() == y0).float().mean().item()
        clean_acc = acc(h0)
        out = {"ckpt": args.ckpt, "mode": model.mode, "seed": ck["args"]["seed"], "aug": ck["args"].get("aug", "full"), "n": N, "clean_acc": clean_acc,
               "flip": {}, "feat": {}, "acc_loss": {}, "feature_norm_between_images": norm}
        for family, table in (("colour", COLOUR), ("geometry", GEOM)):
            for name, f in table.items():
                xi = ((f(pix) - mean) / std).float()
                hi = encode(model, xi, device)
                out["feat"][name] = ((hi - h0).norm(dim=1).mean().item()) / norm
                out["acc_loss"][name] = clean_acc - acc(hi)
                wi = words(model, hi)
                if w0 is not None:
                    out["flip"][name] = (wi != w0).float().mean().item()
    fam = lambda d, names: sum(d[n] for n in names) / len(names)
    out["family"] = {"colour": {k: fam(out[k], list(COLOUR)) for k in ("feat", "acc_loss") + (("flip",) if out["flip"] else ())},
                     "geometry": {k: fam(out[k], list(GEOM)) for k in ("feat", "acc_loss") + (("flip",) if out["flip"] else ())}}
    dest = args.out or os.path.join(os.path.dirname(args.ckpt), "sens.json")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    json.dump(out, open(dest, "w"), indent=2, sort_keys=True)
    f = out["family"]
    print("clean probe %.3f | colour: flip %s feat %.3f acc loss %.3f | geometry: flip %s feat %.3f acc loss %.3f" % (
        clean_acc, "%.3f" % f["colour"]["flip"] if "flip" in f["colour"] else "-", f["colour"]["feat"], f["colour"]["acc_loss"],
        "%.3f" % f["geometry"]["flip"] if "flip" in f["geometry"] else "-", f["geometry"]["feat"], f["geometry"]["acc_loss"]))
    print("wrote", dest)


if __name__ == "__main__":
    main()
