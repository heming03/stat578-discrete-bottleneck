"""Print the pilot table: one row per run (or per arm, mean over the seeds present), joining runs/analysis/results.csv
(probes, used bits) with runs/<run>/attributes.json (certified bits, word reliability, robustness, transformation probes).

    python pilot_table.py [--arms]
"""
import argparse
import csv
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def family(name):
    n = name
    for pre in ("c100_",):
        n = n[len(pre):] if n.startswith(pre) else n
    aug = "crop" if n.startswith("crop_") else "full"
    n = n[len("crop_"):] if aug == "crop" else n
    if re.fullmatch(r"floor_s\d+", n):
        return "floor", None, aug
    if re.fullmatch(r"cont_s\d+", n):
        return "continuous", None, aug
    m = re.fullmatch(r"contk(\d+)_s\d+", n)
    if m:
        return "continuous k", int(m[1]), aug
    m = re.fullmatch(r"V(\d+)_s\d+", n)
    if m:
        return "hard one-hot", int(m[1]), aug
    m = re.fullmatch(r"V(\d+)_relaxed_s\d+", n)
    if m:
        return "relaxed", int(m[1]), aug
    m = re.fullmatch(r"V(\d+)_relaxedbal_s\d+", n)
    if m:
        return "relaxed+bal", int(m[1]), aug
    m = re.fullmatch(r"(?:big)?V(\d+)_(?:bal[0-9.]+_)?s\d+", n)
    if m:
        return "hard one-hot", int(m[1]), aug
    m = re.fullmatch(r"sigk(\d+)_s\d+", n)
    if m:
        return "bits softmax-Jac", int(m[1]), aug
    m = re.fullmatch(r"quantk(\d+)_s\d+", n)
    if m:
        return "bits identity", int(m[1]), aug
    m = re.fullmatch(r"clipk(\d+)_s\d+", n)
    if m:
        return "bits clipped", int(m[1]), aug
    m = re.fullmatch(r"msym(\d+)x(\d+)_s\d+", n)
    if m:
        return "multi-symbol", int(m[1]) * int(m[2]).bit_length(), aug
    return "other", None, aug


def load():
    rows = {}
    with open(os.path.join(RUNS, "analysis", "results.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["run"]] = r
    out = []
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "attributes.json"))):
        name = os.path.basename(os.path.dirname(path))
        a = json.load(open(path))
        r = rows.get(name, {})
        fam, size, aug = family(name)
        def num(k):
            try:
                return float(r[k])
            except (KeyError, ValueError, TypeError):
                return float("nan")
        d = {"run": name, "family": fam, "size": size, "aug": aug, "seed": a.get("seed"),
             "lin": 100 * num("sender_linear"), "knn": 100 * num("sender_knn"), "col": num("sender_color_r2"),
             "exp_H": num("exp_H")}
        s = a["sender"]
        d.update(rot4=s["tasks"]["rot4"], perm6=s["tasks"]["perm6"], bright3=s["tasks"]["bright3"], flip2=s["tasks"]["flip2"],
                 zoom3=s["tasks"]["zoom3"], quad4=s["tasks"]["quad4"], reid1=s["reid"]["top1"], c100=s.get("c100", float("nan")),
                 le10=s["label_eff"]["10"]["linear"], nc1=s["nc1"], align=s["align"], unif=s["uniform"])
        rb = s["robust"]
        d["rob_clean"] = rb["clean"]
        d["rob_drop"] = sum(rb["clean"] - rb[c] for c in rb if c != "clean") / (len(rb) - 1)
        for c in ("gray", "noise", "blur", "perm", "contrast"):
            d["rob_" + c] = rb[c]
        if "channel" in a:
            c = a["channel"]
            d.update(bits_test=c["test"]["bits_all"], bits_train=c["train"]["bits_all"], bits128_test=c["test"]["bits_128"], bits128_train=c["train"]["bits_128"])
        w = a.get("words", {})
        d["kappa"] = w.get("kappa", float("nan"))
        d["agree"] = w.get("agree", w.get("bit_agree", float("nan")))
        d["word_info"] = w.get("word_info")
        out.append(d)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", action="store_true", help="average over seeds")
    p.add_argument("--words", action="store_true", help="print what the words say (excess MI in bits)")
    args = p.parse_args()
    rows = load()
    keys = ["lin", "knn", "col", "bits_test", "bits_train", "kappa", "reid1", "c100", "le10", "rob_drop", "perm6", "bright3", "rot4", "zoom3", "quad4", "flip2"]
    if args.arms:
        groups = {}
        for d in rows:
            groups.setdefault((d["family"], d["size"], d["aug"]), []).append(d)
        rows = []
        for (fam, size, aug), ds in groups.items():
            m = {k: sum(x.get(k, float("nan")) for x in ds) / len(ds) for k in keys}
            m.update(run="%s %s%s (n=%d)" % (fam, "" if size is None else size, " crop" if aug == "crop" else "", len(ds)), family=fam, size=size, aug=aug, word_info=ds[0].get("word_info"))
            rows.append(m)
    rows.sort(key=lambda d: (d["family"], d["size"] or 0, d["aug"], d["run"]))
    print("%-34s %5s %5s %5s | %6s %6s %5s | %5s %5s %5s | %5s | %5s %5s %5s %5s %5s %5s" % (
        "", "lin", "knn", "colR2", "b_test", "b_trn", "kappa", "reid1", "c100", "le10", "rdrop", "perm6", "brig3", "rot4", "zoom3", "quad4", "flip2"))
    for d in rows:
        f = lambda k, s=1.0, w=5, p=1: ("%*.*f" % (w, p, d.get(k, float("nan")) * s))
        print("%-34s %s %s %s | %s %s %s | %s %s %s | %s | %s %s %s %s %s %s" % (
            d["run"][:34], f("lin"), f("knn"), f("col", 1, 5, 2), f("bits_test", 1, 6, 2), f("bits_train", 1, 6, 2), f("kappa", 1, 5, 2),
            f("reid1", 100), f("c100", 100), f("le10", 100), f("rob_drop", 100), f("perm6", 100), f("bright3", 100), f("rot4", 100), f("zoom3", 100), f("quad4", 100), f("flip2", 100)))
    if args.words:
        print("\nexcess MI between the word and an attribute (bits); word entropy H")
        names = ["class", "mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right", "H_word"]
        print("%-34s " % "" + " ".join("%7s" % n[:7] for n in names))
        for d in rows:
            wi = d.get("word_info")
            if wi:
                print("%-34s " % d["run"][:34] + " ".join("%7.3f" % wi[n] for n in names))


if __name__ == "__main__":
    main()
