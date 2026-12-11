"""Independent recomputation of the headline numbers of the judged blocks from the raw per-run files, WITHOUT importing any gate or analysis module of game/.

    python audit/recompute_headlines.py            (from the repository root; reads game/runs/*/readouts.json, game/runs_core/**, writes audit/headline_recomputation.txt)

Each number below is recomputed with plain numpy/scipy from the raw files and compared with the value that the corresponding gate stored in runs_core/*_verdict.json or that the report notes quote.  A line
reads  OK  when the two agree within the stated tolerance and  MISMATCH  otherwise (the script exits with status 1 if any line mismatches).  Blocks covered: first gate (HA), L (ladder), X (heterogeneous), BC
(selection against capacity), R (relaxed message bits), E1 (synthetic world: SE1 to SE10 except SE10b).  The point is a second, independent implementation: an error that sits in a shared helper of game/ would be caught here.
"""
import argparse
import csv
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "game")
lines, bad, skipped = [], [], []


def J(path):
    try:
        return json.load(open(os.path.join(G, path)))
    except (OSError, ValueError):
        return None


def sender_probe(name):
    r = J("runs/%s/readouts.json" % name)
    return None if r is None else 100.0 * r["sender"]["linear"]["acc"]


def mean_probe(prefix, seeds):
    v = [sender_probe("%s_s%d" % (prefix, s)) for s in seeds]
    return None if any(x is None for x in v) else float(np.mean(v))


def stored_e2(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def check(label, value, stored, tol):
    if value is None or stored is None:
        lines.append("SKIP      %-70s recomputed %s, stored %s" % (label, value, stored))
        return
    ok = abs(value - stored) <= tol
    lines.append("%-9s %-70s recomputed %9.4f  stored %9.4f  (tol %.3g)" % ("OK" if ok else "MISMATCH", label, value, stored, tol))
    if not ok:
        bad.append(label)


def main(argv=None):
    global G
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=G, help="the directory that holds runs/, runs_core/, runs_synth/ (default: game/)")
    ap.add_argument("--out", default=os.path.join(ROOT, "audit", "headline_recomputation.txt"))
    args = ap.parse_args(argv)
    G = args.game_dir
    # ---- first gate: HA, V = 128, confirmatory seeds 2-4, raw scale
    ha = []
    for s in (2, 3, 4):
        f, c = sender_probe("V128_s%d" % s), sender_probe("crop_V128_s%d" % s)
        rf, rc = sender_probe("cont_s%d" % s), sender_probe("crop_cont_s%d" % s)
        if None in (f, c, rf, rc):
            ha = None
            break
        ha.append((f - c) - (rf - rc))
    gv = J("runs_core/gate_verdict.json")
    check("HA interaction at V=128, seeds 2-4, raw points (mean)", None if ha is None else float(np.mean(ha)), None if not gv else gv["HA"]["scales"]["raw"]["mean"], 1e-6)

    # ---- block L: ladder cells (Sender probe, seed means)
    lv = J("runs_core/ladder_verdict.json")
    cells = {"SimCLR T=0.5, shared, MLP head, NT-Xent": ("simclr_T0.5", range(3)), "SimCLR T=0.1, shared, MLP head, NT-Xent": ("simclr_T0.1", range(3)), "L1 separate encoders": ("simclr_T0.1_sep", range(3)),
             "L2 + linear heads": ("simclr_T0.1_seplin", range(3)), "L3 + one-sided loss (= game)": ("simclr_T0.1_gamelike", range(2)), "continuous game (5 seeds)": ("cont", range(5))}
    for lab, (pre, seeds) in cells.items():
        check("L: %s" % lab, mean_probe(pre, seeds), None if not lv else lv["cells"][lab]["mean"], 1e-6)

    # ---- block X: Sender probes and eta
    xv = J("runs_core/het_verdict.json")
    xcells = {"het continuous": "x_lumchroma_cont", "het V=2048": "x_lumchroma_V2048", "het V=128": "x_lumchroma_V128", "het 32 bits": "x_lumchroma_sigk32", "lum-lum continuous": "x_lum_cont", "lum-lum V=2048": "x_lum_V2048"}
    for lab, pre in xcells.items():
        check("X: %s Sender probe" % lab, mean_probe(pre, range(2)), None if not xv else xv["cells"][lab]["sender"], 1e-6)
    for lab, pre in (("het V=128", "x_lumchroma_V128"), ("het V=2048", "x_lumchroma_V2048"), ("lum-lum V=2048", "x_lum_V2048")):
        etas = []
        for s in range(2):
            a = J("runs_core/%s_s%d/attributes.json" % (pre, s))
            etas.append(None if a is None else a["word_info"]["class"] / a["word_info"]["H_word"])
        check("X: eta of %s (mean of per-run ratios)" % lab, None if None in etas else float(np.mean(etas)), None if not xv else xv["cells"][lab]["eta"], 1e-6)
    gap = None
    if xv:
        gap = mean_probe("x_lumchroma_cont", range(2)) - mean_probe("x_lumchroma_V2048", range(2))
    check("X: HX1 compression gap (het continuous - het V=2048)", gap, None if not xv else xv["HX1"]["gap"], 1e-6)

    # ---- block BC: rho against the model-free change of shared bits, seed means
    sv = J("runs_core/view_shared_info.json")
    bv = J("runs_core/bc_verdict.json")
    attrs = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation", "edges", "top_minus_bottom", "left_minus_right"]
    chans = {"V128": ("V128", "crop_V128", 5, 5), "V2048": ("V2048", "crop_V2048", 5, 2), "7 bits": ("sigk7", "crop_sigk7", 2, 2), "128 bits": ("sigk128", "crop_sigk128", 2, 2), "continuous": ("cont", "crop_cont", 5, 5)}
    for lab, (fp, cp, nf, nc) in chans.items():
        def bits(prefix, n):
            out = []
            for s in range(n):
                b = J("runs_core/%s_s%d/backbone_probes.json" % (prefix, s))
                if b is None:
                    return None
                out.append([b["attr"][a]["bits"] for a in attrs])
            return np.array(out).mean(0)
        f, c = bits(fp, nf), bits(cp, nc)
        if f is None or c is None or sv is None:
            check("BC: rho %s" % lab, None, None, 0)
            continue
        dS = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in attrs])
        rho = float(spearmanr(dS, c - f)[0])
        check("BC: Spearman rho for %s" % lab, rho, None if not bv else bv["channels"][lab]["rho"], 1e-9)

    # ---- block R: matched message test, V = 128 relaxed, seed means of the bounds
    for V in (4, 32, 128, 512, 2048):
        hard, soft = [], []
        for s in (0, 1):
            a = J("runs_core/V%d_relaxed_s%d/attributes.json" % (V, s))
            if a is not None:
                hard.append(a["channel"]["full"]["test"]["bits_128"])
                soft.append(a["channel"]["full"]["train"]["bits_128"])
        if hard:
            lines.append("INFO      R: V=%-4d hard test bound %.2f bits, soft training-pass bound %.2f bits (two-seed means)" % (V, np.mean(hard), np.mean(soft)))

    # ---- block E1 (synthetic factorised world): word shares, backbone changes and the agreement with the registered theory, recomputed from runs_synth/*/eval.json
    ev = J("runs_core/synth_verdict.json")
    FAC = ["shape", "colour", "pos", "scale", "bg"]

    def SJ(name):
        return J("runs_synth/%s/eval.json" % name)

    def seed_values(prefix, getter, seeds=range(5)):
        vals = []
        for s_ in seeds:
            r = SJ("%s_s%d" % (prefix, s_))
            if r is None:
                return None
            vals.append(getter(r))
        return vals

    def mphi(prefix, f, seeds=range(5)):
        v = seed_values(prefix, lambda r: r["word"]["mi_frac"][f], seeds)
        return None if v is None else float(np.mean(v))

    def stored(key, *path):
        d = ev
        for k in (key,) + path:
            if d is None:
                return None
            d = d.get(k) if isinstance(d, dict) else None
        return d

    check("E1 SE1: mean phi_colour, colour shared, V=8", mphi("syn_cs_V8", "colour"), stored("SE1", "phi", "colour"), 1e-9)
    tops = seed_values("syn_cs_V8", lambda r: max(FAC, key=lambda f: r["word"]["mi_frac"][f]) == "colour")
    check("E1 SE1: seeds (of 5) in which the colour has the largest share", None if tops is None else float(sum(tops)), stored("SE1", "colour_largest_in_seeds"), 0)
    check("E1 SE2: mean phi_colour, colour unshared, V=8", mphi("syn_cu_V8", "colour"), stored("SE2", "phi", "colour"), 1e-9)
    others = [mphi("syn_cu_V8", f) for f in FAC if f != "colour"]
    check("E1 SE2: sum of the other four mean shares, colour unshared, V=8", None if None in others else float(np.sum(others)), stored("SE2", "sum_other"), 1e-3)
    a_, b_ = mphi("syn_cu_V64", "shape"), mphi("syn_cs_V64", "shape")
    check("E1 SE4: phi_shape(CU, V=64) - phi_shape(CS, V=64)", None if None in (a_, b_) else a_ - b_, stored("SE4", "difference"), 1e-9)
    bits = lambda pre, f: seed_values(pre, lambda r: r["sender"][f]["bits"])
    cu64, cs64, cuc, csc = bits("syn_cu_V64", "shape"), bits("syn_cs_V64", "shape"), bits("syn_cu_cont", "shape"), bits("syn_cs_cont", "shape")
    D = None if None in (cu64, cs64, cuc, csc) else float(np.mean([(a1 - b1) - (a2 - b2) for a1, b1, a2, b2 in zip(cu64, cs64, cuc, csc)]))
    check("E1 SE5: mean interaction D on the Sender's shape bits at V=64", D, stored("SE5", "mean"), 1e-9)
    l_, s6 = mphi("syn_cs_V8_long", "colour"), mphi("syn_cs_V8", "colour")
    check("E1 SE7: |phi_colour(18,000 steps) - phi_colour(6,000 steps)|", None if None in (l_, s6) else abs(l_ - s6), stored("SE7", "difference"), 1e-9)
    gain = seed_values("syn_cs_V8", lambda r: r["sender"]["colour"]["bits"] - r["dynamics"][0]["sender"]["colour"])
    check("E1 SE8: mean colour gain over the floor, colour shared, V=8 (bits)", None if gain is None else float(np.mean(gain)), stored("SE8", "colour_gain_V8"), 1e-9)
    dbg = seed_values("syn_cs_V8", lambda r: r["sender"]["bg"]["bits"] - r["dynamics"][0]["sender"]["bg"])
    check("E1 SE8: mean background change over the floor, colour shared, V=8 (bits)", None if dbg is None else float(np.mean(dbg)), stored("SE8", "bg_change_V8"), 1e-9)
    # SE3: non-colour factors at V = 8 and V = 256 (mean phi >= 0.25) and the Spearman correlation of V with the summed non-colour share over V = 8..256
    sums = []
    for V in (8, 16, 32, 64, 128, 256):
        parts = [mphi("syn_cs_V%d" % V, f) for f in FAC if f != "colour"]
        sums.append(None if None in parts else float(np.sum(parts)))
    if None not in sums and ev is not None:
        check("E1 SE3: Spearman(V, summed non-colour share) over V = 8..256, colour shared", float(spearmanr([8, 16, 32, 64, 128, 256], sums)[0]), stored("SE3", "spearman"), 1e-3)
        n8 = sum(mphi("syn_cs_V8", f) >= 0.25 for f in FAC if f != "colour")
        n256 = sum(mphi("syn_cs_V256", f) >= 0.25 for f in FAC if f != "colour")
        check("E1 SE3: non-colour factors with mean phi >= 0.25 at V=8", float(n8), stored("SE3", "n_noncolour_at_V8"), 0)
        check("E1 SE3: non-colour factors with mean phi >= 0.25 at V=256", float(n256), stored("SE3", "n_noncolour_at_V256"), 0)
    # SE6: phi_colour along eps_colour at V = 8
    dose = [mphi(p_, "colour") for p_ in ("syn_cs_V8", "syn_d0.2_V8", "syn_d0.5_V8", "syn_d0.8_V8", "syn_cu_V8")]
    sv6 = stored("SE6", "phi_colour")
    if None not in dose and sv6:
        check("E1 SE6: largest deviation of phi_colour(eps) from the stored dose-response", float(np.max(np.abs(np.array(dose) - np.array(sv6)))), 0.0, 1e-9)
    # SE9: ResNet-18, colour shared, V = 8, seeds 0-2
    for f in ("colour", "shape"):
        check("E1 SE9: ResNet-18 mean phi_%s, colour shared, V=8" % f, mphi("rn_cs_V8", f, range(3)), stored("SE9", "phi", f), 1e-9)
    th = J("runs_core/synth_theory_predictions.json")
    if th is not None and ev is not None:
        ta, ob = [], []
        for cond, pre in (("colour_shared", "syn_cs"), ("colour_unshared", "syn_cu")):
            for V in (4, 8, 16, 32, 64, 128, 256):
                for f in FAC:
                    ta.append(th["conditions"][cond]["per_V"][str(V)]["phi"][f])
                    ob.append(mphi("%s_V%d" % (pre, V), f))
        check("E1 SE10: Spearman(theory v1 phi, observed phi) over 70 cells", None if None in ob else float(spearmanr(ta, ob)[0]), stored("SE10", "spearman"), 1e-9)

    # ---- block E2 (background-contrast dose-response and the second world W2): recomputed from runs_synth/*/eval.json and runs_synth/accessibility_e2.json
    e2 = J("runs_core/synth2_verdict.json")
    if e2 is not None:
        def cname(V, c, s_):
            return "syn_cs_V%d_s%d" % (V, s_) if c == 1.0 else "syn2_cs_V%d_c%02d_s%d" % (V, round(100 * c), s_)

        def cphi(V, c, f):
            v = [(SJ(cname(V, c, s_)) or {}).get("word", {}).get("mi_frac", {}).get(f) for s_ in range(5)]
            return None if None in v else float(np.mean(v))

        check("E2 ES1: mean phi_colour, V=4, c=0.05", cphi(4, 0.05, "colour"), stored_e2(e2, "ES1", "mean_phi_colour"), 1e-9)
        for V in (4, 8):
            seq = [cphi(V, c, "colour") for c in (1.0, 0.5, 0.25, 0.1, 0.05)]
            if None not in seq:
                check("E2 ES2: largest fall of mean phi_colour along the contrast, V=%d" % V, float(max(seq[i] - seq[i + 1] for i in range(4))), stored_e2(e2, "ES2", "V%d" % V, "largest_fall"), 1e-9)
        acc = [(SJ(cname(8, 0.05, s_)) or {}).get("game", {}).get("acc") for s_ in range(5)]
        check("E2 ES4: mean game accuracy, V=8, c=0.05", None if None in acc else float(np.mean(acc)), stored_e2(e2, "ES4", "mean_game_accuracy"), 1e-9)
        w2 = [SJ("syn2_%s_V%d_s%d" % (t_, V, s_)) for t_ in ("w2cs", "w2cu") for V in (4, 8, 16, 64) for s_ in range(3)]
        if all(w2):
            for f in FAC:
                x_ = [r["word"]["mi_frac"][f] for r in w2]
                y_ = [r["sender"][f]["bits"] - r["dynamics"][0]["sender"][f] for r in w2]
                rho_ = float(spearmanr(x_, y_)[0])
                check("E2 ES5: Spearman(phi, backbone change) over the 24 W2 runs, %s" % f, rho_, stored_e2(e2, "ES5", "spearman_by_factor", f), 1e-9)
        acc_rows = J("runs_synth/accessibility_e2.json")
        if acc_rows:
            for c_ in (1.0, 0.5, 0.25, 0.1, 0.05):
                v_ = [r["sender"]["share"]["bg"] for r in acc_rows if abs(float(r["contrast"]) - c_) < 1e-9]
                if v_:
                    check("E2 ES3: mean initial variance share of the background, c=%g" % c_, float(np.mean(v_)), stored_e2(e2, "ES3", "mean_bg_share_by_contrast", str(c_)), 1e-9)

    # ---- block H (SimCLR with a 7-bit bottleneck): probes, interaction and the code's class share, recomputed from runs/*/readouts.json and runs_core/*/simclr_code.json
    hv = J("runs_core/simclr_verdict.json")
    if hv is not None:
        cells = {"cont_full": "simclr_T0.5", "cont_crop": "simclr_T0.5_crop", "b7_full": "simclrb7sig", "b7_crop": "simclrb7sig_crop"}
        P = {k: [sender_probe("%s_s%d" % (pre, s_)) for s_ in range(3)] for k, pre in cells.items()}
        if all(None not in v_ for v_ in P.values()):
            I_ = [(P["b7_full"][i] - P["b7_crop"][i]) - (P["cont_full"][i] - P["cont_crop"][i]) for i in range(3)]
            check("H HS1: mean interaction of the 7-bit SimCLR code (points, 3 seeds)", float(np.mean(I_)), hv["HS1"]["mean"], 1e-6)
            for k in cells:
                check("H probes: %s mean" % k, float(np.mean(P[k])), float(np.mean(hv["probes"][k])), 1e-6)
        for k, pre in (("b7_full", "simclrb7sig"), ("b7_crop", "simclrb7sig_crop")):
            codes = [J("runs_core/%s_s%d/simclr_code.json" % (pre, s_)) for s_ in range(3)]
            if all(c_ is not None for c_ in codes):
                etas = []
                for c_ in codes:
                    etas.append(c_["I_class"] / c_["H_word"] if "I_class" in c_ and "H_word" in c_ else None)
                if None not in etas:
                    check("H HS2: mean eta of the %s code (mean of per-run ratios)" % k, float(np.mean(etas)), hv["HS2"]["cells"][k]["eta"], 1e-6)

    # ---- block E3 (a perfectly shared class factor, world W3, and the duration at V = 4): recomputed from runs_synth/syn3_*/eval.json
    e3 = J("runs_core/synth3_verdict.json")
    if e3 is not None:
        def w3(V, c, s_):
            return SJ("syn3_w3_V%d_%s_s%d" % (V, "c100" if c == 1.0 else "c05", s_))

        def w3phi(V, c, f):
            v_ = [(w3(V, c, s_) or {}).get("word", {}).get("mi_frac", {}).get(f) for s_ in range(5)]
            return None if None in v_ else float(np.mean(v_))

        check("E3 EC1/EC2: mean phi_shape, V=8, c=1", w3phi(8, 1.0, "shape"), stored_e2(e3, "EC2", "mean_phi_shape"), 1e-9)
        a1, a2 = w3phi(8, 0.05, "shape"), w3phi(8, 1.0, "shape")
        check("E3 EC3: phi_shape(V=8, c=0.05) - phi_shape(V=8, c=1)", None if None in (a1, a2) else a1 - a2, stored_e2(e3, "EC3", "difference"), 1e-9)
        check("E3 EC4: mean phi_shape, V=64, c=1", w3phi(64, 1.0, "shape"), stored_e2(e3, "EC4", "mean_phi_shape"), 1e-9)
        t54 = [SJ("syn3_cs_V4_t54k_s%d" % s_) for s_ in range(5)]
        if all(t54):
            check("E3 EC5: mean phi_bg after 54,000 steps, V=4, colour shared", float(np.mean([r["word"]["mi_frac"]["bg"] for r in t54])), stored_e2(e3, "EC5", "mean_phi_bg"), 1e-9)
            check("E3 EC6: mean phi_colour after 54,000 steps", float(np.mean([r["word"]["mi_frac"]["colour"] for r in t54])), stored_e2(e3, "EC6", "mean_phi_colour"), 1e-9)
        allw3 = [w3(V, c, s_) for V in (4, 8, 16, 64) for c in (1.0, 0.05) for s_ in range(5)]
        if all(allw3):
            for f in FAC:
                x_ = [r["word"]["mi_frac"][f] for r in allw3]
                y_ = [r["sender"][f]["bits"] - r["dynamics"][0]["sender"][f] for r in allw3]
                check("E3 EC7: Spearman(phi, backbone change) over the 40 W3 runs, %s" % f, float(spearmanr(x_, y_)[0]), stored_e2(e3, "EC7", "spearman_by_factor", f), 1e-9)

    # ---- the blocks of the 2026-11-21 wave (written before their results existed and tested on fabricated roots: audit/tests_recompute.py)
    COLOUR6 = ["mean_r", "mean_g", "mean_b", "brightness", "contrast", "saturation"]
    LAYOUT3 = ["edges", "top_minus_bottom", "left_minus_right"]
    NINE = COLOUR6 + LAYOUT3

    # block G and the five-seed interaction table: the per-seed raw interaction of every channel in runs_core/core_summary.json
    cs = J("runs_core/core_summary.json")
    if cs is not None and cs.get("interaction"):
        base_of = {"one-hot V=4": "V4", "one-hot V=128": "V128", "one-hot V=2048": "V2048", "7 bits": "sigk7", "128 bits": "sigk128"}
        for lab, inter in cs["interaction"].items():
            if lab not in base_of:
                continue
            for sd, stored_v in sorted(inter.get("per_seed", {}).get("raw", {}).items()):
                a_ = [sender_probe("%s_s%s" % (n_, sd)) for n_ in (base_of[lab], "crop_" + base_of[lab], "cont", "crop_cont")]
                check("G: raw interaction of %s, seed %s" % (lab, sd), None if None in a_ else (a_[0] - a_[1]) - (a_[2] - a_[3]), stored_v, 1e-6)

    # block BC5 (the same rule with five seeds in every cell): Spearman rho per channel
    b5 = J("runs_core/bc5_verdict.json")
    if b5 is not None and sv is not None and "channels" in b5:
        full_crop = {"V128": ("V128", "crop_V128"), "V2048": ("V2048", "crop_V2048"), "7 bits": ("sigk7", "crop_sigk7"), "128 bits": ("sigk128", "crop_sigk128"), "continuous": ("cont", "crop_cont")}
        for lab, (fp, cp) in full_crop.items():
            if lab not in b5["channels"]:
                continue
            rows = {}
            for tag, pre in (("f", fp), ("c", cp)):
                bs = [J("runs_core/%s_s%d/backbone_probes.json" % (pre, s_)) for s_ in range(5)]
                rows[tag] = None if any(b_ is None for b_ in bs) else np.array([[b_["attr"][a]["bits"] for a in attrs] for b_ in bs]).mean(0)
            if rows["f"] is not None and rows["c"] is not None:
                dS_ = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in attrs])
                check("BC5: Spearman rho for %s (five seeds)" % lab, float(spearmanr(dS_, rows["c"] - rows["f"])[0]), b5["channels"][lab]["rho"], 1e-9)

    # block DR (dose-response of the augmentation)
    dv = J("runs_core/dose_verdict.json")
    if dv is not None:
        def dpm(prefix, ch):
            return mean_probe("%s_%s" % (prefix, ch) if prefix else ch, range(3))
        col_axis = [(0.0, "crop", "crop"), (0.25, "dose_jit0.25", "jit0.25"), (0.5, "dose_jit0.5", "jit0.5"), (1.0, "", "full")]
        crop_axis = [(0.2, "", "full"), (0.5, "dose_cs0.5", "cs0.5"), (0.8, "dose_cs0.8", "cs0.8"), (1.0, "color", "color")]
        svd = J("runs_core/view_shared_info_dose.json")
        pcol = {(lev, ch): dpm(pre, ch) for lev, pre, _ in col_axis for ch in ("V128", "cont")}
        if all(v_ is not None for v_ in pcol.values()):
            dv_ = {lev: pcol[(1.0, "V128")] - pcol[(lev, "V128")] for lev, _, _ in col_axis}
            dc_ = {lev: pcol[(1.0, "cont")] - pcol[(lev, "cont")] for lev, _, _ in col_axis}
            for lev, _, _ in col_axis:
                check("DR1: extra loss of V=128 over the continuous channel, colour dose s=%g" % lev, dv_[lev] - dc_[lev], stored_e2(dv, "DR1", "I", str(lev)), 1e-6)
            if svd is not None:
                scol = [float(np.mean([svd["policies"][pol][a]["shared_bits"] for a in COLOUR6])) for _, _, pol in col_axis]
                check("DR3: Spearman(model-free colour bits, drop of V=128) over the four colour policies", float(spearmanr(scol, [dv_[lev] for lev, _, _ in col_axis])[0]), stored_e2(dv, "DR3", "spearman"), 1e-9)
        pcrp = {(lev, ch): dpm(pre, ch) for lev, pre, _ in crop_axis for ch in ("V128", "cont")}
        if all(v_ is not None for v_ in pcrp.values()):
            pv_ = [pcrp[(lev, "V128")] for lev, _, _ in crop_axis]
            check("DR4: fall of the V=128 probe from the full pipeline to no crop", pv_[0] - pv_[-1], stored_e2(dv, "DR4", "fall_V128"), 1e-6)
            check("DR4: fall of the continuous probe from the full pipeline to no crop", pcrp[(0.2, "cont")] - pcrp[(1.0, "cont")], stored_e2(dv, "DR4", "fall_cont"), 1e-6)
            if svd is not None:
                slay = [float(np.mean([svd["policies"][pol][a]["shared_bits"] for a in LAYOUT3])) for _, _, pol in crop_axis]
                check("DR5: Spearman(model-free layout bits, drop of V=128) over the four crop policies", float(spearmanr(slay, [pv_[0] - x_ for x_ in pv_])[0]), stored_e2(dv, "DR5", "spearman"), 1e-9)

    # blocks H and F1 (SimCLR with a quantised projection): interactions, colour-group change of the backbone's probe bits, rho
    f1 = J("runs_core/f1_verdict.json")
    if f1 is not None and sv is not None:
        chn = {"7 bits": "simclrb7sig", "32 bits": "simclrb32sig", "128 bits": "simclrb128sig", "continuous": "simclr_T0.5"}
        nm = lambda pre, aug, s_: "%s%s_s%d" % (pre, "_crop" if aug == "crop" else "", s_)
        pf = {(ch, aug): [sender_probe(nm(pre, aug, s_)) for s_ in range(3)] for ch, pre in chn.items() for aug in ("full", "crop")}
        if all(None not in v_ for v_ in pf.values()):
            drop_ = {ch: float(np.mean(pf[(ch, "full")]) - np.mean(pf[(ch, "crop")])) for ch in chn}
            for ch in ("7 bits", "32 bits", "128 bits"):
                check("F1a: interaction of the %s SimCLR projection (points)" % ch, drop_[ch] - drop_["continuous"], stored_e2(f1, "F1a", "interaction", ch), 1e-6)

        def bb(name):
            b_ = J("runs_core/%s/backbone_probes.json" % name)
            return None if b_ is None else np.array([b_["attr"][a]["bits"] for a in NINE])
        dS_ = np.array([sv["policies"]["crop"][a]["shared_bits"] - sv["policies"]["full"][a]["shared_bits"] for a in NINE])
        for ch, pre in chn.items():
            fb = [bb(nm(pre, "full", s_)) for s_ in range(3)]
            cb = [bb(nm(pre, "crop", s_)) for s_ in range(3)]
            if any(x_ is None for x_ in fb + cb):
                continue
            d_ = np.mean(cb, axis=0) - np.mean(fb, axis=0)
            check("F1b: colour-group change of the backbone bits, SimCLR %s" % ch, float(d_[:6].mean()), stored_e2(f1, "F1b", "colour_group_change", ch), 1e-9)
            check("F1c: Spearman rho (model-free change, backbone change), SimCLR %s" % ch, float(spearmanr(dS_, d_)[0]), stored_e2(f1, "F1c", "rho", ch), 1e-9)

    # block OPT (200-epoch diagnostics)
    ov = J("runs_core/opt_verdict.json")
    if ov is not None:
        def oname(ch, aug, s_):
            return "opt_%s_%s_s%d" % (ch, aug, s_)
        ip = {(ch, aug, s_): sender_probe(oname(ch, aug, s_)) for ch in ("cont", "V128") for aug in ("full", "crop") for s_ in (0, 1)}
        if all(v_ is not None for v_ in ip.values()):
            i200 = [(ip[("V128", "full", s_)] - ip[("V128", "crop", s_)]) - (ip[("cont", "full", s_)] - ip[("cont", "crop", s_)]) for s_ in (0, 1)]
            check("OPT1: mean interaction at 200 epochs (points, two seeds)", float(np.mean(i200)), stored_e2(ov, "OPT1", "mean_I200"), 1e-6)
        for ch in ("cont", "V128"):
            for aug in ("full", "crop"):
                for s_ in (0, 1):
                    path = os.path.join(G, "runs", oname(ch, aug, s_), "gradlog.csv")
                    if os.path.exists(path):
                        rows = list(csv.DictReader(open(path)))
                        late = [float(r_["sender_cos"]) for r_ in rows if 180 <= int(r_["epoch"]) < 200]
                        if late:
                            check("OPT2: late successive-gradient cosine, %s %s seed %d" % (ch, aug, s_), float(np.mean(late)), stored_e2(ov, "OPT2", "late_cosine", "%s %s s%d" % (ch, aug, s_)), 1e-9)
        for ch, key in (("V128", "colour_group_change_20_to_200_hard_crop"), ("cont", "colour_group_change_20_to_200_cont_crop")):
            stored_list = stored_e2(ov, "OPT3", key)
            for s_ in (0, 1):
                bits_ = {}
                for e_ in (20, 200):
                    b_ = J("runs_core/%s_e%d/backbone_probes.json" % (oname(ch, "crop", s_), e_))
                    bits_[e_] = None if b_ is None else float(np.mean([b_["attr"][a]["bits"] for a in COLOUR6]))
                if None not in bits_.values() and stored_list:
                    check("OPT3: colour-group change 20 -> 200 epochs, %s crop-only seed %d" % (ch, s_), bits_[200] - bits_[20], stored_list[s_], 1e-9)

    # block K100 (CIFAR-100): paired interactions, raw scale with the 95% t interval
    kv = J("runs_core/k100_verdict.json")
    if kv is not None:
        for rule, tgt in (("K1", "V2048"), ("K2", "V128")):
            per = []
            for s_ in range(3):
                q = [sender_probe(n_ % s_) for n_ in ("c100_" + tgt + "_s%d", "c100_crop_" + tgt + "_s%d", "c100_cont_s%d", "c100_crop_cont_s%d")]
                per.append(None if None in q else (q[0] - q[1]) - (q[2] - q[3]))
            if None not in per and isinstance(stored_e2(kv, rule, "raw"), list):
                m_, sd_ = float(np.mean(per)), float(np.std(per, ddof=1))
                h_ = float(student_t.ppf(0.975, 2)) * sd_ / np.sqrt(3)
                st_ = kv[rule]["raw"]
                check("K100 %s: mean raw interaction (points, 3 seeds)" % rule, m_, st_[0], 1e-6)
                check("K100 %s: lower end of the 95%% t interval" % rule, m_ - h_, st_[1], 2e-3)
                check("K100 %s: upper end of the 95%% t interval" % rule, m_ + h_, st_[2], 2e-3)

    # block L2 (2 x 2 x 2 factorial of the ladder): effects by ordinary least squares on the +-1 design, Shapley shares by enumeration
    l2 = J("runs_core/ladder2_verdict.json")
    if l2 is not None and "effects" in l2:
        cell_names = {(0, 0, 0): "simclr_T0.1", (1, 0, 0): "simclr_T0.1_sep", (1, 1, 0): "simclr_T0.1_seplin", (1, 1, 1): "simclr_T0.1_gamelike",
                      (0, 1, 0): "simclr_T0.1_shlin", (0, 0, 1): "simclr_T0.1_shone", (0, 1, 1): "simclr_T0.1_shlinone", (1, 0, 1): "simclr_T0.1_sepone"}
        cells_ = list(cell_names)
        yy = np.array([[sender_probe("%s_s%d" % (cell_names[c_], s_)) if sender_probe("%s_s%d" % (cell_names[c_], s_)) is not None else np.nan for s_ in range(3)] for c_ in cells_])
        if not np.isnan(yy).any():
            sgn = np.array([[2 * a_ - 1 for a_ in c_] for c_ in cells_], dtype=float)
            cols = {"A": sgn[:, 0], "B": sgn[:, 1], "C": sgn[:, 2], "AB": sgn[:, 0] * sgn[:, 1], "AC": sgn[:, 0] * sgn[:, 2], "BC": sgn[:, 1] * sgn[:, 2], "ABC": sgn[:, 0] * sgn[:, 1] * sgn[:, 2]}
            X_ = np.column_stack([np.ones(8)] + list(cols.values()))
            beta = np.linalg.lstsq(X_, yy, rcond=None)[0]              # (8, 3): intercept and one coefficient per effect, per seed
            for k_, n_ in enumerate(cols, start=1):
                check("L2: factorial effect %s (mean over seeds, points; OLS on the +-1 design)" % n_, float(np.mean(2.0 * beta[k_])), l2["effects"][n_]["mean"], 1e-9)
            cidx = {c_: i_ for i_, c_ in enumerate(cells_)}
            shap = {f_: [] for f_ in "ABC"}
            for s_ in range(3):
                for f_ in "ABC":
                    tot_ = 0.0
                    for order in itertools.permutations(range(3)):
                        state = [0, 0, 0]
                        for j_ in order:
                            before = yy[cidx[tuple(state)], s_]
                            if j_ == "ABC".index(f_):
                                state[j_] = 1
                                tot_ += (before - yy[cidx[tuple(state)], s_]) / 6.0
                                break
                            state[j_] = 1
                    shap[f_].append(tot_)
            for f_ in "ABC":
                check("L2: Shapley share of factor %s of the gap (points, mean over seeds)" % f_, float(np.mean(shap[f_])), l2["shapley_points"][f_][0], 1e-9)

    # ---- block E4 (exchange rate between the colour's information and the background's visibility), from runs_synth/syn4_*/eval.json; the bootstrap intervals and the pixel-variance predictor are not recomputed here
    e4 = J("runs_core/synth4_verdict.json")
    if e4 is not None and stored_e2(e4, "EX2", "f") is not None:
        EPS4, CS4 = (0.0, 0.2, 0.4), (0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)

        def top_factor(r, step=None):
            if step is None:
                ph = r["word"]["mi_frac"]
            else:
                q = [d_ for d_ in r["dynamics"] if d_.get("step") == step and "word" in d_]
                if not q:
                    return None
                ph = q[0]["word"]["mi_frac"]
            return max(FAC, key=lambda f_: ph[f_])
        cells4 = {(e_, c_): [SJ("syn4_V4_e%02d_c%02d_s%d" % (round(100 * e_), round(100 * c_), s_)) for s_ in range(5, 10)] for e_ in EPS4 for c_ in CS4}
        if all(all(r_ is not None for r_ in rs) for rs in cells4.values()):
            f4 = {k_: float(np.mean([top_factor(r_) == "colour" for r_ in rs])) for k_, rs in cells4.items()}
            for e_ in EPS4:
                stored_f = stored_e2(e4, "EX2", "f", "eps%g" % e_)
                check("E4: largest deviation of the colour-top fractions f(eps=%g, c) from the stored row" % e_, float(max(abs(f4[(e_, c_)] - x_) for c_, x_ in zip(CS4, stored_f))), 0.0, 1e-9)
            check("E4 EX4: f(eps=0, c=0.25) - f(eps=0.4, c=0.25)", f4[(0.0, 0.25)] - f4[(0.4, 0.25)], stored_e2(e4, "EX4", "difference"), 1e-9)
            check("E4 EX5: f(eps=0.4, c=0.05) - f(eps=0.4, c=0.5)", f4[(0.4, 0.05)] - f4[(0.4, 0.5)], stored_e2(e4, "EX5", "difference"), 1e-9)
            same = [top_factor(r_, 300) == top_factor(r_) for rs in cells4.values() for r_ in rs]
            check("E4 EX6: fraction of the 105 runs whose top factor at step 300 is the final one", float(np.mean(same)), stored_e2(e4, "EX6", "fraction_same"), 1e-9)

            def crossing(row):
                for i_, x_ in enumerate(row):
                    if x_ >= 0.5:
                        if i_ == 0:
                            return CS4[0]
                        return float(np.exp(np.interp(0.5, [row[i_ - 1], row[i_]], [np.log(CS4[i_ - 1]), np.log(CS4[i_])])))
                return CS4[-1]
            for e_ in EPS4:
                check("E4 EX7: contrast c_50 at which the colour fraction crosses 0.5, eps=%g (interpolated in log c)" % e_, crossing([f4[(e_, c_)] for c_ in CS4]), stored_e2(e4, "EX7", "c50", str(e_)), 1e-9)
            for e_, c_ in ((0.0, 0.25), (0.4, 0.05), (0.2, 0.12)):
                rs = cells4[(e_, c_)]
                key = "eps%g c%g" % (e_, c_)
                check("E4 cell %s: mean game accuracy" % key, float(np.mean([r_["game"]["acc"] for r_ in rs])), stored_e2(e4, "cells", key, "mean_game_acc"), 1e-9)
                check("E4 cell %s: mean phi_colour" % key, float(np.mean([r_["word"]["mi_frac"]["colour"] for r_ in rs])), stored_e2(e4, "cells", key, "mean_phi_colour"), 1e-9)

    # ---- block E5 (the class factor against invisible or uninformative competitors), from runs_synth/syn5_*/eval.json and runs_synth/accessibility_e5.json
    e5 = J("runs_core/synth5_verdict.json")
    if e5 is not None and stored_e2(e5, "EQ6", "mean_phi") is not None:
        CS5, VS5 = (1.0, 0.1, 0.05, 0.03, 0.02, 0.01), (4, 8)
        cells5 = {(V_, c_): [SJ("syn5_V%d_c%02d_s%d" % (V_, round(100 * c_), s_)) for s_ in range(10, 15)] for V_ in VS5 for c_ in CS5}
        if all(all(r_ is not None for r_ in rs) for rs in cells5.values()):
            mp = lambda V_, c_, f_="shape": float(np.mean([r_["word"]["mi_frac"][f_] for r_ in cells5[(V_, c_)]]))
            check("E5 EQ1: mean phi_shape, V=8, c=1", mp(8, 1.0), stored_e2(e5, "EQ1", "mean_phi_shape"), 1e-9)
            check("E5 EQ2: mean phi_shape, V=8, c=0.01", mp(8, 0.01), stored_e2(e5, "EQ2", "mean_phi_shape"), 1e-9)
            worst = max(mp(V_, CS5[i_]) - mp(V_, CS5[i_ + 1]) for V_ in VS5 for i_ in range(len(CS5) - 1))
            check("E5 EQ3: largest fall of the mean phi_shape with a lower contrast", float(worst), stored_e2(e5, "EQ3", "largest_fall_with_lower_contrast"), 1e-9)
            wins = sum(max(FAC, key=lambda f_: r_["word"]["mi_frac"][f_]) == "shape" for r_ in cells5[(4, 0.01)])
            check("E5 EQ4: seeds (of 5) in which the class factor has the largest share, V=4, c=0.01", float(wins), stored_e2(e5, "EQ4", "class_factor_largest_in_seeds"), 0)
            for V_ in VS5:
                row = [mp(V_, c_) for c_ in CS5]
                cross = None
                for i_, x_ in enumerate(row):
                    if x_ >= 0.5:
                        cross = CS5[0] if i_ == 0 else float(np.exp(np.interp(0.5, [row[i_ - 1], row[i_]], [np.log(CS5[i_ - 1]), np.log(CS5[i_])])))
                        break
                st_ = stored_e2(e5, "EQ6", "contrast_at_which_phi_shape_reaches_0.5", "V%d" % V_)
                check("E5 EQ6: contrast at which the mean phi_shape first reaches 0.5, V=%d (None counts as 0)" % V_, 0.0 if cross is None else cross, 0.0 if st_ is None else st_, 1e-9)
            rows_a = J("runs_synth/accessibility_e5.json")
            if rows_a:
                share = {(round(float(r_["contrast"]), 4), int(r_["seed"])): r_["sender"]["share"] for r_ in rows_a}
                info5 = {}
                for f_, K_, eps_ in zip(FAC, (6, 8, 9, 3, 4), (0.0, 1.0, 1.0, 0.3, 0.3)):
                    e_ = eps_ * (2 - eps_)
                    p_, q_ = 1 - e_ + e_ / K_, e_ / K_
                    info5[f_] = float(np.log2(K_) + p_ * np.log2(p_) + ((K_ - 1) * q_ * np.log2(q_) if q_ > 0 else 0.0))
                agree = 0
                for (V_, c_), rs in cells5.items():
                    for s_, r_ in zip(range(10, 15), rs):
                        pred = max(FAC, key=lambda f_: info5[f_] * share[(round(c_, 4), s_)][f_])
                        agree += pred == max(FAC, key=lambda f_: r_["word"]["mi_frac"][f_])
                st_ = stored_e2(e5, "EQ5", "agreement_of_60_runs", "network-level product")
                check("E5 EQ5: runs (of 60) in which information x the untrained Sender's feature-variance share names the observed top factor", float(agree), None if st_ is None else float(st_), 0)

    # ---- block F2 (the temperature-matched SimCLR profile), from runs/simclr*T01*/readouts.json and runs_core/<run>/backbone_probes.json (written 2026-11-22 before its results existed)
    f2 = J("runs_core/f2_verdict.json")
    if f2 is not None and sv is not None and stored_e2(f2, "F2b", "G5") is not None:
        pre2 = {"7 bits": "simclrT01b7sig", "32 bits": "simclrT01b32sig", "128 bits": "simclrT01b128sig", "continuous": "simclr_T0.1"}
        nm2 = lambda pre, aug, s_: "%s%s_s%d" % (pre, "_crop" if aug == "crop" else "", s_)

        def bb2(name):
            b_ = J("runs_core/%s/backbone_probes.json" % name)
            return None if b_ is None else np.array([b_["attr"][a]["bits"] for a in NINE])
        for ch, pre in pre2.items():
            fb = [bb2(nm2(pre, "full", s_)) for s_ in range(3)]
            cb = [bb2(nm2(pre, "crop", s_)) for s_ in range(3)]
            if any(x_ is None for x_ in fb + cb):
                continue
            d_ = np.mean(cb, axis=0) - np.mean(fb, axis=0)
            check("F2 G5 (mean change of the five non-saturation colour attributes), SimCLR T 0.1, %s" % ch, float(d_[:5].mean()), stored_e2(f2, "F2b", "G5", ch), 1e-9)
        pf2 = {(ch, aug): [sender_probe(nm2(pre, aug, s_)) for s_ in range(3)] for ch, pre in pre2.items() for aug in ("full", "crop")}
        if all(None not in v_ for v_ in pf2.values()):
            dr2 = {ch: float(np.mean(pf2[(ch, "full")]) - np.mean(pf2[(ch, "crop")])) for ch in pre2}
            check("F2d: probe lost by the continuous SimCLR channel without colour jitter, T 0.1 (points)", dr2["continuous"], stored_e2(f2, "F2d", "drop_continuous"), 1e-6)
            check("F2e: loss of the 7-bit channel minus loss of the 128-bit channel (points)", dr2["7 bits"] - dr2["128 bits"], stored_e2(f2, "F2e", "drop_7_bits_minus_drop_128_bits"), 1e-6)

    # ---- block E6 (the channel-by-augmentation interaction in a world where the class factor can be taken), from runs_synth/syn6_*/eval.json (written 2026-11-22 before its results existed)
    e6 = J("runs_core/synth6_verdict.json")
    if e6 is not None and stored_e2(e6, "EI1", "I_V8") is not None:
        def nm6(w_, ch_, c_, s_):
            return "syn6_%s_%s_c%02d_s%d" % (w_, "cont" if ch_ == "cont" else "V%d" % ch_, round(100 * c_), s_)

        def inter6(ch_, c_):
            out_ = []
            for s_ in range(20, 25):
                r_ = {k_: SJ(nm6(k_[0], k_[1], c_, s_)) for k_ in (("u", ch_), ("s", ch_), ("u", "cont"), ("s", "cont"))}
                if any(x_ is None for x_ in r_.values()):
                    return None
                b_ = lambda x_: x_["sender"]["shape"]["bits"]
                out_.append((b_(r_[("u", ch_)]) - b_(r_[("s", ch_)])) - (b_(r_[("u", "cont")]) - b_(r_[("s", "cont")])))
            return out_
        i8, ic, i64 = inter6(8, 0.05), inter6(8, 1.0), inter6(64, 0.05)
        if i8 is not None:
            check("E6 EI1: mean interaction at V=8, c=0.05 (bit)", float(np.mean(i8)), stored_e2(e6, "EI1", "I_V8"), 1e-9)
            c8s = [SJ(nm6("s", 8, 0.05, s_)) for s_ in range(20, 25)]
            c8u = [SJ(nm6("u", 8, 0.05, s_)) for s_ in range(20, 25)]
            if all(x_ is not None for x_ in c8s + c8u):
                check("E6 EI2: mean phi_colour in the colour-shared world, V=8, c=0.05", float(np.mean([r_["word"]["mi_frac"]["colour"] for r_ in c8s])), stored_e2(e6, "EI2", "phi_colour_S"), 1e-9)
                check("E6 EI2: mean phi_shape in the colour-unshared world, V=8, c=0.05", float(np.mean([r_["word"]["mi_frac"]["shape"] for r_ in c8u])), stored_e2(e6, "EI2", "phi_shape_U"), 1e-9)
        if ic is not None:
            check("E6 EI3: mean interaction at V=8, c=1 (bit)", float(np.mean(ic)), stored_e2(e6, "EI3", "I_V8_c1"), 1e-9)
        if i64 is not None:
            check("E6 EI4: mean interaction at V=64, c=0.05 (bit)", float(np.mean(i64)), stored_e2(e6, "EI4", "I_V64"), 1e-9)


    # ---- blocks E8, E9, E7 (guided initialisation, curriculum and resets, the capacity edge), from runs_synth/syn8_*, syn9_*, syn7_* (registered 2026-11-23 before their runs); numpy only, the information of a code is recomputed here
    SIZES = (6, 8, 9, 3, 4)
    FACS = ("shape", "colour", "pos", "scale", "bg")

    def code_info(name, eps):
        """I(M; b) in bits of the code in codes.npy: the symbol of each of the 5,184 latent states, the Receiver seeing a view in which each factor is redrawn with probability eps_j (effective noise e = eps (2 - eps) for two views)."""
        try:
            a_ = np.load(os.path.join(G, "runs_synth", name, "codes.npy")).astype(int)
        except OSError:
            return None
        n_ = int(np.prod(SIZES))
        V_ = int(a_.max()) + 1
        W_ = np.zeros((V_, n_))
        W_[a_, np.arange(n_)] = 1.0
        cent_ = W_.reshape((V_,) + SIZES)
        for j_, k_ in enumerate(SIZES):
            e_ = eps[FACS[j_]] * (2 - eps[FACS[j_]])
            Q_ = (1 - e_) * np.eye(k_) + e_ / k_
            cent_ = np.moveaxis(np.tensordot(cent_, Q_, axes=([j_ + 1], [0])), -1, j_ + 1)
        cnt_ = W_.sum(1)
        pm_ = cnt_ / n_
        nz_ = pm_ > 0
        c_ = cent_.reshape(V_, n_)[nz_] / cnt_[nz_, None]
        return float(np.log2(n_) + (pm_[nz_] * (c_ * np.log2(np.maximum(c_, 1e-300))).sum(1)).sum())

    e8 = J("runs_core/synth8_verdict.json")
    th8 = J("runs_core/synth_theory_predictions_w8.json")
    if e8 is not None and th8 is not None:
        def nm8(w_, V_, i_, s_):
            return "syn8_%s_V%d_%s_s%d" % (w_, V_, i_, s_)

        def rho8(w_, V_, i_):
            out_ = []
            for s_ in range(40, 45):
                r_ = SJ(nm8(w_, V_, i_, s_))
                if r_ is None:
                    return None
                ci_ = code_info(nm8(w_, V_, i_, s_), r_["eps"])
                if ci_ is None:
                    return None
                out_.append(ci_ / th8["worlds"][w_]["per_V"][str(V_)]["I_opt"])
            return out_

        def phi8(w_, V_, i_):
            r_ = [SJ(nm8(w_, V_, i_, s_)) for s_ in range(40, 45)]
            return None if any(x_ is None for x_ in r_) else [x_["word"]["mi_frac"]["shape"] for x_ in r_]

        a_, b_ = phi8("s6", 8, "cb"), phi8("s6", 8, "none")
        if a_ is not None and b_ is not None and stored_e2(e8, "EA1", "mean") is not None:
            check("E8 EA1: mean phi_c(cb) - phi_c(none), s6 V=8", float(np.mean(np.array(a_) - np.array(b_))), stored_e2(e8, "EA1", "mean"), 1e-9)
        a_, b_ = rho8("s6", 16, "ckb"), rho8("s6", 16, "none")
        if a_ is not None and b_ is not None and stored_e2(e8, "EA2", "mean") is not None:
            check("E8 EA2: mean rho_obj(ckb) - rho_obj(none), s6 V=16 (information of the learned code recomputed)", float(np.mean(np.array(a_) - np.array(b_))), stored_e2(e8, "EA2", "mean"), 1e-6)
        a_, b_ = rho8("st", 6, "cb"), rho8("st", 6, "none")
        if a_ is not None and b_ is not None and stored_e2(e8, "EA5b", "mean") is not None:
            check("E8 EA5b: mean rho_obj(cb) - rho_obj(none), st V=6", float(np.mean(np.array(a_) - np.array(b_))), stored_e2(e8, "EA5b", "mean"), 1e-6)


    e8b = J("runs_core/synth8b_verdict.json")
    if e8b is not None:
        def nm8b(V_, i_, s_):
            return ("syn8_s6_V%d_%s_s%d" if i_ in ("none", "cb", "kb", "ckb") else "syn8b_s6_V%d_%s_s%d") % (V_, i_, s_)

        def start_r(r_):
            d_ = [x_ for x_ in r_["dynamics"] if x_["step"] == 0 and not x_.get("after_reset")][0]
            return d_["sender"]["shape"] - d_["sender"]["colour"]

        inits8b = ("none", "cb", "kb", "ckb", "pb", "sb", "psb")
        r8_ = [SJ(nm8b(8, i_, s_)) for i_ in inits8b for s_ in range(40, 45)]
        if all(x_ is not None for x_ in r8_) and stored_e2(e8b, "EB1", "spearman") is not None:
            check("E8b EB1: Spearman(R, phi_c) over the 35 runs, V=8", float(spearmanr([start_r(x_) for x_ in r8_], [x_["word"]["mi_frac"]["shape"] for x_ in r8_])[0]), stored_e2(e8b, "EB1", "spearman"), 1e-9)
        cb_ = [SJ(nm8b(8, "cb", s_)) for s_ in range(40, 45)]
        ckb_ = [SJ(nm8b(8, "ckb", s_)) for s_ in range(40, 45)]
        if all(x_ is not None for x_ in cb_ + ckb_) and stored_e2(e8b, "EB2", "mean") is not None:
            check("E8b EB2: mean phi_c(cb) - phi_c(ckb), V=8", float(np.mean([x_["word"]["mi_frac"]["shape"] - y_["word"]["mi_frac"]["shape"] for x_, y_ in zip(cb_, ckb_)])), stored_e2(e8b, "EB2", "mean"), 1e-9)

        # EB0 / EB4 (the rules EB1-EB3 are VOID when EB0 fails: the stored summary is then the descriptive table and the list of failing cells)
        if stored_e2(e8b, "EB4", "cells", "V8 sb", "phi_class") is not None:
            sb8_ = [SJ(nm8b(8, "sb", s_)) for s_ in range(40, 45)]
            psb8_ = [SJ(nm8b(8, "psb", s_)) for s_ in range(40, 45)]
            if all(x_ is not None for x_ in sb8_ + psb8_):
                check("E8b EB4: mean phi_c of the cell sb, V=8", float(np.mean([x_["word"]["mi_frac"]["shape"] for x_ in sb8_])), stored_e2(e8b, "EB4", "cells", "V8 sb", "phi_class"), 1e-9)
                check("E8b EB4: mean R of the cell psb, V=8", float(np.mean([start_r(x_) for x_ in psb8_])), stored_e2(e8b, "EB4", "cells", "V8 psb", "R"), 1e-9)
        if e8b.get("EB0", {}).get("failed_cells") is not None:
            nfail_ = 0
            for V_ in (8, 16):
                for i_ in ("pb", "sb", "psb"):
                    rs_ = [SJ(nm8b(V_, i_, s_)) for s_ in range(40, 45)]
                    if all(x_ is not None for x_ in rs_):
                        nfail_ += int(any((ag_["after"]["colour"] > 1.0 or ag_["after"]["shape"] > 1.5 or ag_["before"]["shape"] > 1.0) for x_ in rs_ for ag_ in x_["pretrain"]["agents"].values()))
            check("E8b EB0: number of cells whose manipulation check fails (recomputed run by run)", float(nfail_), float(len(e8b["EB0"]["failed_cells"])), 1e-9)

    e9 = J("runs_core/synth9_verdict.json")
    th9 = J("runs_core/synth_theory_predictions_w9.json")
    if e9 is not None and th9 is not None:
        def nm9(V_, sch_, s_):
            return "syn9_V%d_%s_s%d" % (V_, sch_, s_)

        us_ = [SJ(nm9(16, "US", s_)) for s_ in range(50, 55)]
        ss_ = [SJ(nm9(16, "SS", s_)) for s_ in range(50, 55)]
        if all(x_ is not None for x_ in us_ + ss_) and stored_e2(e9, "EC1", "mean") is not None:
            check("E9 EC1: mean phi_c(US) - phi_c(SS), V=16", float(np.mean([x_["word"]["mi_frac"]["shape"] - y_["word"]["mi_frac"]["shape"] for x_, y_ in zip(us_, ss_)])), stored_e2(e9, "EC1", "mean"), 1e-9)
            ra_, rb_ = [], []
            for s_, x_, y_ in zip(range(50, 55), us_, ss_):
                ia_, ib_ = code_info(nm9(16, "US", s_), x_["eps"]), code_info(nm9(16, "SS", s_), y_["eps"])
                if ia_ is None or ib_ is None:
                    break
                opt_ = th9["worlds"]["s"]["per_V"]["16"]["I_opt"]
                ra_.append(ia_ / opt_)
                rb_.append(ib_ / opt_)
            if len(ra_) == 5 and stored_e2(e9, "EC3", "mean") is not None:
                check("E9 EC3: mean rho_obj(US) - rho_obj(SS), V=16 (information of the learned code recomputed)", float(np.mean(np.array(ra_) - np.array(rb_))), stored_e2(e9, "EC3", "mean"), 1e-6)

    e7 = J("runs_core/synth7_verdict.json")
    if e7 is not None:
        grids7 = {"d0": (16, 32, 64, 128, 256), "d1": (16, 32, 64, 128, 256, 512, 1024, 2048), "d2": (16, 32, 64, 128, 256, 512, 1024, 2048), "d3": (64, 128, 256, 512, 1024, 2048),
                  "d4": (128, 256, 512, 1024, 2048), "inv": (16, 32, 64, 128, 256, 512, 1024, 2048)}

        def edges7(w_):
            out_ = []
            for s_ in range(60, 65):
                bs_ = []
                for V_ in grids7[w_]:
                    r_ = SJ("syn7_%s_s_V%d_s%d" % (w_, V_, s_))
                    if r_ is None:
                        return None
                    bs_.append(r_["sender"]["shape"]["bits"])
                lv_ = 1.29
                below_ = [i_ for i_, b_ in enumerate(bs_) if b_ < lv_]
                if not below_:
                    out_.append(np.log2(grids7[w_][0]))
                elif below_[-1] == len(bs_) - 1:
                    out_.append(np.log2(grids7[w_][-1]) + 0.5)
                else:
                    i_ = below_[-1]
                    x0_, x1_ = np.log2(grids7[w_][i_]), np.log2(grids7[w_][i_ + 1])
                    out_.append(x0_ + (lv_ - bs_[i_]) / (bs_[i_ + 1] - bs_[i_]) * (x1_ - x0_))
            return out_

        e3_, e0_ = edges7("d3"), edges7("d0")
        if e3_ is not None and e0_ is not None and stored_e2(e7, "ER1", "mean") is not None:
            check("E7 ER1: mean edge(d3) - edge(d0), bits of log2 V", float(np.mean(np.array(e3_) - np.array(e0_))), stored_e2(e7, "ER1", "mean"), 1e-9)
        if e0_ is not None and stored_e2(e7, "ER6", "edge", "d0", "log2V_mean") is not None:
            check("E7 ER6: mean edge of d0 (log2 V)", float(np.mean(e0_)), stored_e2(e7, "ER6", "edge", "d0", "log2V_mean"), 1e-9)
        for w_ in ("d1", "d2", "d3", "d4", "inv"):
            ew_ = edges7(w_)
            if ew_ is not None and stored_e2(e7, "ER6", "edge", w_, "log2V_mean") is not None:
                check("E7 ER6: mean edge of %s (log2 V)" % w_, float(np.mean(ew_)), stored_e2(e7, "ER6", "edge", w_, "log2V_mean"), 1e-9)

    # ---- blocks E9b (the E9 schedules with a restarted learning rate, seeds 70-74), E7b (E7 on extended grids) and CU (augmentation curricula on CIFAR-10), registered 2026-11-24; skipped until their verdict files exist
    e9b = J("runs_core/synth9b_verdict.json")
    th9b = J("runs_core/synth_theory_predictions_w9.json")
    if e9b is not None and th9b is not None:
        us_b = [SJ("syn9b_V16_US_s%d" % s_) for s_ in range(70, 75)]
        ss_b = [SJ("syn9b_V16_SS_s%d" % s_) for s_ in range(70, 75)]
        if all(x_ is not None for x_ in us_b + ss_b) and stored_e2(e9b, "ED1", "mean") is not None:
            check("E9b ED1: mean phi_c(US) - phi_c(SS), V=16", float(np.mean([x_["word"]["mi_frac"]["shape"] - y_["word"]["mi_frac"]["shape"] for x_, y_ in zip(us_b, ss_b)])), stored_e2(e9b, "ED1", "mean"), 1e-9)
            ra_, rb_ = [], []
            for s_, x_, y_ in zip(range(70, 75), us_b, ss_b):
                ia_, ib_ = code_info("syn9b_V16_US_s%d" % s_, x_["eps"]), code_info("syn9b_V16_SS_s%d" % s_, y_["eps"])
                if ia_ is None or ib_ is None:
                    break
                opt_ = th9b["worlds"]["s"]["per_V"]["16"]["I_opt"]
                ra_.append(ia_ / opt_)
                rb_.append(ib_ / opt_)
            if len(ra_) == 5 and stored_e2(e9b, "ED3", "mean") is not None:
                check("E9b ED3: mean rho_obj(US) - rho_obj(SS), V=16 (information of the learned code recomputed)", float(np.mean(np.array(ra_) - np.array(rb_))), stored_e2(e9b, "ED3", "mean"), 1e-6)
        su_b = [SJ("syn9b_V16_SU_s%d" % s_) for s_ in range(70, 75)]
        su_9 = [SJ("syn9_V16_SU_s%d" % s_) for s_ in range(50, 55)]
        if all(x_ is not None for x_ in su_b + su_9) and stored_e2(e9b, "ED5a", "mean") is not None:
            check("E9b ED5a: mean phi_c(SU) of E9b minus that of E9, V=16 (unpaired)", float(np.mean([x_["word"]["mi_frac"]["shape"] for x_ in su_b]) - np.mean([x_["word"]["mi_frac"]["shape"] for x_ in su_9])), stored_e2(e9b, "ED5a", "mean"), 1e-9)

    e7b = J("runs_core/synth7b_verdict.json")
    if e7b is not None:
        grids7b = {"d0": (4, 8, 16, 32, 64, 128, 256), "d1": (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048), "d2": (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048), "d3": (64, 128, 256, 512, 1024, 2048),
                   "d4": (128, 256, 512, 1024, 2048), "inv": (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)}
        for w_, gr_ in grids7b.items():
            es_ = []
            for s_ in range(60, 65):
                bs_ = []
                for V_ in gr_:
                    r_ = SJ("syn7_%s_s_V%d_s%d" % (w_, V_, s_))
                    if r_ is None:
                        bs_ = None
                        break
                    bs_.append(r_["sender"]["shape"]["bits"])
                if bs_ is None:
                    es_ = None
                    break
                below_ = [i_ for i_, b_ in enumerate(bs_) if b_ < 1.29]
                if not below_:
                    es_.append(np.log2(gr_[0]))
                elif below_[-1] == len(bs_) - 1:
                    es_.append(np.log2(gr_[-1]) + 0.5)
                else:
                    i_ = below_[-1]
                    x0_, x1_ = np.log2(gr_[i_]), np.log2(gr_[i_ + 1])
                    es_.append(x0_ + (1.29 - bs_[i_]) / (bs_[i_ + 1] - bs_[i_]) * (x1_ - x0_))
            if es_ is not None and stored_e2(e7b, "ER6", "edge", w_, "log2V_mean") is not None:
                check("E7b ER6: mean edge of %s on the extended grid (log2 V)" % w_, float(np.mean(es_)), stored_e2(e7b, "ER6", "edge", w_, "log2V_mean"), 1e-9)

    cu = J("runs_core/cu_verdict.json")
    if cu is not None:
        fc_ = [sender_probe("cu_V128_FC_s%d" % s_) for s_ in range(5)]
        cc_ = [sender_probe("crop_V128_s%d" % s_) for s_ in range(5)]
        cf_ = [sender_probe("cu_V128_CF_s%d" % s_) for s_ in range(5)]
        ff_ = [sender_probe("V128_s%d" % s_) for s_ in range(5)]
        if all(x_ is not None for x_ in fc_ + cc_) and stored_e2(cu, "CU1", "mean") is not None:
            check("CU1: mean probe(FC) - probe(CC), V = 128 (points)", float(np.mean(np.array(fc_) - np.array(cc_))), stored_e2(cu, "CU1", "mean"), 1e-9)
        if all(x_ is not None for x_ in cf_ + ff_) and stored_e2(cu, "CU2", "mean") is not None:
            check("CU2: mean probe(FF) - probe(CF), V = 128 (points)", float(np.mean(np.array(ff_) - np.array(cf_))), stored_e2(cu, "CU2", "mean"), 1e-9)
        cfc_ = [sender_probe("cu_cont_FC_s%d" % s_) for s_ in range(3)]
        ccc_ = [sender_probe("crop_cont_s%d" % s_) for s_ in range(3)]
        cff_ = [sender_probe("cont_s%d" % s_) for s_ in range(3)]
        if all(x_ is not None for x_ in fc_[:3] + cc_[:3] + ff_[:3] + cfc_ + ccc_ + cff_) and stored_e2(cu, "CU3", "mean") is not None:
            sh_ = [(fc_[i_] - cc_[i_]) / (ff_[i_] - cc_[i_]) for i_ in range(3)]
            sc_ = [(cfc_[i_] - ccc_[i_]) / (cff_[i_] - ccc_[i_]) for i_ in range(3)]
            check("CU3: mean over seeds 0-2 of S(V = 128) - S(continuous)", float(np.mean(np.array(sh_) - np.array(sc_))), stored_e2(cu, "CU3", "mean"), 1e-9)

    # ---- block E10 (revival of unused symbols, registered 2026-11-26, seeds 90-94); written before any E10 result was read
    e10 = J("runs_core/synth10_verdict.json")
    th10 = J("runs_core/synth_theory_predictions_w10.json")
    if e10 is not None and th10 is not None:
        def cell10(w_, V_, arm_):
            out_ = []
            for s_ in range(90, 95):
                nm_ = "syn10_%s_V%d_%s_s%d" % (w_, V_, arm_, s_)
                r_ = SJ(nm_)
                try:
                    a_ = np.load(os.path.join(G, "runs_synth", nm_, "codes.npy")).astype(int)
                except OSError:
                    return None
                if r_ is None:
                    return None
                I_ = code_info(nm_, r_["eps"])
                out_.append((r_["sender"]["shape"]["bits"], len(set(a_.tolist())) / V_, I_ / th10["worlds"][w_]["per_V"][str(V_)]["I_opt"]))
            return np.array(out_)

        for rule_, w_, V_ in (("E10-1", "d4", 256), ("E10-2", "d4", 128), ("E10-4", "d0", 16)):
            R_, B_ = cell10(w_, V_, "R"), cell10(w_, V_, "B")
            if R_ is not None and B_ is not None and stored_e2(e10, rule_, "mean") is not None:
                check("%s: mean class bits R - B, %s V=%d" % (rule_, w_, V_), float(np.mean(R_[:, 0] - B_[:, 0])), stored_e2(e10, rule_, "mean"), 1e-9)
        for rule_, w_, V_ in (("E10-3", "d4", 64), ("E10-5", "d0", 8)):
            R_ = cell10(w_, V_, "R")
            if R_ is not None and stored_e2(e10, rule_, "B_R") is not None:
                check("%s: mean class bits of R, %s V=%d" % (rule_, w_, V_), float(np.mean(R_[:, 0])), stored_e2(e10, rule_, "B_R"), 1e-9)
        for cn_, w_, V_ in (("d4_V256", "d4", 256), ("d4_V128", "d4", 128), ("d0_V16", "d0", 16), ("d4_V64", "d4", 64), ("d0_V8", "d0", 8)):
            R_, B_ = cell10(w_, V_, "R"), cell10(w_, V_, "B")
            if R_ is not None and B_ is not None and stored_e2(e10, "E10-0", "cells", cn_, "kV_R") is not None:
                check("E10-0 %s: mean k/V of R" % cn_, float(np.mean(R_[:, 1])), stored_e2(e10, "E10-0", "cells", cn_, "kV_R"), 1e-9)
                check("E10-0 %s: mean k/V R - B" % cn_, float(np.mean(R_[:, 1] - B_[:, 1])), stored_e2(e10, "E10-0", "cells", cn_, "diff"), 1e-9)
        P_ = cell10("d4", 256, "P")
        if P_ is not None and stored_e2(e10, "E10-6", "B_P") is not None:
            check("E10-6: mean class bits of P, d4 V=256", float(np.mean(P_[:, 0])), stored_e2(e10, "E10-6", "B_P"), 1e-9)
            check("E10-6: mean k/V of P, d4 V=256", float(np.mean(P_[:, 1])), stored_e2(e10, "E10-6", "kV_P"), 1e-9)
        for rule_, w_, V_ in (("E10-7a", "d4", 256), ("E10-7b", "d0", 16)):
            R_, B_ = cell10(w_, V_, "R"), cell10(w_, V_, "B")
            if R_ is not None and B_ is not None and stored_e2(e10, rule_, "mean") is not None:
                check("%s: mean rho_obj R - B, %s V=%d (information of the learned codes recomputed)" % (rule_, w_, V_), float(np.mean(R_[:, 2] - B_[:, 2])), stored_e2(e10, rule_, "mean"), 1e-6)

    # ---- block E10b (the competitors-first ceiling, registered 2026-11-27, seeds 95-99); written before any E10b result was read.  Independent of game/: the state index is decoded here (mixed radix,
    # shape slowest), the mutual information comes from a two-way count table and g from a dynamic programme over the competitor states instead of the closed formula of synth10b_predictions.py.
    e10b = J("runs_core/synth10b_verdict.json")
    if e10b is not None:
        idx_ = np.arange(6 * 8 * 9 * 3 * 4)
        fac_ = {"shape": idx_ // 864, "colour": (idx_ // 108) % 8, "pos": (idx_ // 12) % 9}

        def share_b(codes_, f_="shape"):
            _, m_ = np.unique(codes_, return_inverse=True)
            tab_ = np.zeros((m_.max() + 1, fac_[f_].max() + 1))
            np.add.at(tab_, (m_, fac_[f_]), 1.0)
            p_ = tab_ / tab_.sum()
            pm_, pf_ = p_.sum(1, keepdims=True), p_.sum(0, keepdims=True)
            nz_ = p_ > 0
            return float((p_[nz_] * np.log2(p_[nz_] / (pm_ @ pf_)[nz_])).sum() / np.log2(tab_.shape[1]))

        def partitions_(n_, parts_, top_):
            if parts_ == 0:
                if n_ == 0:
                    yield []
                return
            for a_ in range(min(n_, top_), -1, -1):
                for rest_ in partitions_(n_ - a_, parts_ - 1, a_):
                    yield [a_] + rest_

        f_best_ = [None] + [max(-sum(c_ / 6 * np.log2(c_ / 6) for c_ in pt_ if c_) for pt_ in partitions_(6, n_, 6)) for n_ in range(1, 7)]
        memo_g_ = {}

        def g_dp(n_, sc_):
            if n_ < sc_:
                return 0.0
            if (n_, sc_) not in memo_g_:
                best_ = np.full(n_ + 1, -np.inf)
                best_[0] = 0.0
                for _state in range(sc_):
                    new_ = np.full(n_ + 1, -np.inf)
                    for used_ in range(n_ + 1):
                        if best_[used_] > -np.inf:
                            for c_ in range(1, min(6, n_ - used_) + 1):
                                new_[used_ + c_] = max(new_[used_ + c_], best_[used_] + f_best_[c_])
                    best_ = new_
                memo_g_[(n_, sc_)] = float(best_.max() / sc_ / np.log2(6))
            return memo_g_[(n_, sc_)]

        sc10b_ = {"d0": 8, "d4": 72}

        def cell10b(w_, V_, arm_):
            out_ = []
            for s_ in range(95, 100):
                nm_ = "syn10b_%s_V%d_%s_s%d" % (w_, V_, arm_, s_)
                r_ = SJ(nm_)
                try:
                    a_ = np.load(os.path.join(G, "runs_synth", nm_, "codes.npy")).astype(int)
                except OSError:
                    return None
                if r_ is None:
                    return None
                k_ = len(set(a_.tolist()))
                out_.append({"share": share_b(a_), "k": k_, "kV": k_ / V_, "gk": g_dp(k_, sc10b_[w_]), "B": r_["sender"]["shape"]["bits"]})
            return out_

        th10b = J("runs_core/synth_theory_predictions_w10b.json")
        for w_, vs_ in (("d4", (72, 96, 160, 192)), ("d0", (8, 12, 24))):
            for V_ in vs_:
                check("E10b prediction g(%s, V=%d) by dynamic programme" % (w_, V_), g_dp(V_, sc10b_[w_]), stored_e2(th10b, "worlds", w_, "per_V", str(V_), "g"), 1e-9)
        arm_cells_ = {"R": (("d4", 72), ("d4", 96), ("d4", 160), ("d4", 192), ("d0", 8), ("d0", 12), ("d0", 24)), "B": (("d4", 96), ("d4", 192), ("d0", 8)), "P": (("d4", 96), ("d4", 192), ("d0", 8))}
        C10b_ = {(w_, V_, arm_): cell10b(w_, V_, arm_) for arm_, cs_ in arm_cells_.items() for w_, V_ in cs_}
        for (w_, V_, arm_), c_ in C10b_.items():
            if arm_ != "B" and c_ is not None and stored_e2(e10b, "E10b-0", "cells", "%s_V%d_%s" % (w_, V_, arm_), "kV") is not None:
                check("E10b-0 mean k/V, %s V=%d %s" % (w_, V_, arm_), float(np.mean([x_["kV"] for x_ in c_])), stored_e2(e10b, "E10b-0", "cells", "%s_V%d_%s" % (w_, V_, arm_), "kV"), 1e-9)
        for rule_, key_ in (("E10b-1", ("d4", 72, "R")), ("E10b-2", ("d4", 96, "R")), ("E10b-3", ("d4", 160, "R")), ("E10b-4", ("d4", 192, "R")), ("E10b-7", ("d0", 12, "R")), ("E10b-8", ("d0", 24, "R"))):
            if C10b_[key_] is not None and stored_e2(e10b, rule_, "mean") is not None:
                check("%s: mean exact class share, %s V=%d %s" % ((rule_,) + key_), float(np.mean([x_["share"] for x_ in C10b_[key_]])), stored_e2(e10b, rule_, "mean"), 1e-9)
        for V_ in (96, 192):
            if C10b_[("d4", V_, "B")] is not None and stored_e2(e10b, "E10b-5", "cells", str(V_), "share") is not None:
                check("E10b-5: mean class share of B, d4 V=%d" % V_, float(np.mean([x_["share"] for x_ in C10b_[("d4", V_, "B")]])), stored_e2(e10b, "E10b-5", "cells", str(V_), "share"), 1e-9)
                check("E10b-5: mean symbols used of B, d4 V=%d" % V_, float(np.mean([x_["k"] for x_ in C10b_[("d4", V_, "B")]])), stored_e2(e10b, "E10b-5", "cells", str(V_), "k"), 1e-9)
            if C10b_[("d4", V_, "P")] is not None and stored_e2(e10b, "E10b-6", "cells", str(V_), "mean") is not None:
                check("E10b-6: mean class share of P, d4 V=%d" % V_, float(np.mean([x_["share"] for x_ in C10b_[("d4", V_, "P")]])), stored_e2(e10b, "E10b-6", "cells", str(V_), "mean"), 1e-9)
        d4c_ = [c_ for (w_, V_, arm_), c_ in C10b_.items() if w_ == "d4"]
        if all(c_ is not None for c_ in d4c_) and stored_e2(e10b, "E10b-9", "mean_abs_error") is not None:
            check("E10b-9: mean |share - g(k used)| over the d4 runs", float(np.mean([abs(x_["share"] - x_["gk"]) for c_ in d4c_ for x_ in c_])), stored_e2(e10b, "E10b-9", "mean_abs_error"), 1e-9)
        for rule_, arm_ in (("E10b-10", "R"), ("E10b-11", "P")):
            R_, B_ = C10b_[("d0", 8, arm_)], C10b_[("d0", 8, "B")]
            if R_ is not None and B_ is not None and stored_e2(e10b, rule_, "mean") is not None:
                check("%s: mean class bits %s - B, d0 V=8" % (rule_, arm_), float(np.mean([x_["B"] - y_["B"] for x_, y_ in zip(R_, B_)])), stored_e2(e10b, rule_, "mean"), 1e-9)

    # ---- block CB (codebook use moved by the usage-balance weight, registered 2026-11-27, seeds 0-4); written before any CB run
    cb = J("runs_core/cb_verdict.json")
    if cb is not None:
        def used_last(run_):
            try:
                rows_ = [x_ for x_ in csv.DictReader(open(os.path.join(G, "runs", run_, "metrics.csv"))) if x_.get("used")]
            except OSError:
                return None
            return float(rows_[-1]["used"]) if rows_ and rows_[-1]["epoch"] == "99" else None

        names_cb = {("full", "0.01"): "V128_s%d", ("crop", "0.01"): "crop_V128_s%d", ("full", "cont"): "cont_s%d", ("crop", "cont"): "crop_cont_s%d"}
        for pol_ in ("full", "crop"):
            for w_ in ("0.1", "0.3"):
                names_cb[(pol_, w_)] = "cb_V128_%s_b%s_s%%d" % (pol_, w_)
        P_cb = {k_: [sender_probe(v_ % s_) for s_ in range(5)] for k_, v_ in names_cb.items()}
        U_cb = {k_: [used_last(v_ % s_) for s_ in range(5)] for k_, v_ in names_cb.items() if k_[1] != "cont"}

        def inter_cb(w_):
            ks_ = (("full", w_), ("crop", w_), ("full", "cont"), ("crop", "cont"))
            if any(x_ is None for k_ in ks_ for x_ in P_cb[k_]):
                return None
            return np.array(P_cb[ks_[0]]) - np.array(P_cb[ks_[1]]) - (np.array(P_cb[ks_[2]]) - np.array(P_cb[ks_[3]]))

        for w_ in ("0.01", "0.1", "0.3"):
            I_ = inter_cb(w_)
            if I_ is not None and stored_e2(cb, "CB5", "interaction", w_, "mean") is not None:
                check("CB interaction at w = %s (points)" % w_, float(I_.mean()), stored_e2(cb, "CB5", "interaction", w_, "mean"), 1e-9)
        for pol_ in ("full", "crop"):
            if all(x_ is not None for x_ in U_cb[(pol_, "0.3")]) and stored_e2(cb, "CB0a", "mean_used", pol_) is not None:
                check("CB0a mean symbols used at w = 0.3, %s" % pol_, float(np.mean(U_cb[(pol_, "0.3")])), stored_e2(cb, "CB0a", "mean_used", pol_), 1e-9)
            if all(x_ is not None for x_ in U_cb[(pol_, "0.1")] + U_cb[(pol_, "0.01")]) and stored_e2(cb, "CB0b", "cells", pol_, "mean") is not None:
                check("CB0b rise of the symbols used from w = 0.01 to 0.1, %s" % pol_, float(np.mean(np.array(U_cb[(pol_, "0.1")]) - np.array(U_cb[(pol_, "0.01")]))), stored_e2(cb, "CB0b", "cells", pol_, "mean"), 1e-9)
        if inter_cb("0.01") is not None and inter_cb("0.3") is not None and stored_e2(cb, "CB2", "mean") is not None:
            check("CB2: I(0.01) - I(0.3)", float((inter_cb("0.01") - inter_cb("0.3")).mean()), stored_e2(cb, "CB2", "mean"), 1e-9)
        if all(x_ is not None for x_ in P_cb[("crop", "0.3")] + P_cb[("crop", "0.01")]) and stored_e2(cb, "CB3", "mean") is not None:
            check("CB3: crop-only probe, w = 0.3 minus w = 0.01", float(np.mean(np.array(P_cb[("crop", "0.3")]) - np.array(P_cb[("crop", "0.01")]))), stored_e2(cb, "CB3", "mean"), 1e-9)
        for rule_, w_ in (("CB1", "0.3"), ("CB4", "0.1")):
            if inter_cb(w_) is not None and stored_e2(cb, rule_, "mean") is not None:
                check("%s: mean interaction at w = %s" % (rule_, w_), float(inter_cb(w_).mean()), stored_e2(cb, rule_, "mean"), 1e-9)

    # ---- block CUb (CU with the learning rate restarted at the switch, registered 2026-11-26); written before any CUb run
    cub = J("runs_core/cub_verdict.json")
    if cub is not None:
        arm_ = {a_: [sender_probe("cub_V128_%s_s%d" % (a_, s_)) for s_ in range(5)] for a_ in ("FFr", "CCr", "FCr", "CFr")}
        ref_ = {"FF": [sender_probe("V128_s%d" % s_) for s_ in range(5)], "CC": [sender_probe("crop_V128_s%d" % s_) for s_ in range(5)],
                "FC": [sender_probe("cu_V128_FC_s%d" % s_) for s_ in range(5)], "CF": [sender_probe("cu_V128_CF_s%d" % s_) for s_ in range(5)]}
        arm_.update(ref_)
        contrasts_ = {"CUb0": (("FFr", "CCr"), None), "CUb1": (("FCr", "CCr"), None), "CUb2": (("FFr", "CFr"), None), "CUb3": (("FF", "CF"), ("FFr", "CFr")), "CUb4": (("FC", "CC"), ("FCr", "CCr")), "CUb5": (("FCr", "CFr"), None)}
        for rule_, (p_, q_) in contrasts_.items():
            keys_ = list(p_) + (list(q_) if q_ else [])
            stored_ = stored_e2(cub, rule_, "mean")
            if stored_ is None:
                stored_ = stored_e2(cub, rule_, "would_be", "mean")
            if any(x_ is None for k_ in keys_ for x_ in arm_[k_]) or stored_ is None:
                continue
            d_ = np.array(arm_[p_[0]]) - np.array(arm_[p_[1]])
            if q_:
                d_ = d_ - (np.array(arm_[q_[0]]) - np.array(arm_[q_[1]]))
            check("%s: mean contrast (points)" % rule_, float(np.mean(d_)), stored_, 1e-9)

    # ---- block E11 (the price of readability, registered 2026-11-27, seeds 100-104); written before any E11 run.  Own reading of the runs and own exact class share (count table); statuses re-derived here.
    e11 = J("runs_core/synth11_verdict.json")
    if e11 is not None:
        eps11_ = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
        idx_ = np.arange(6 * 8 * 9 * 3 * 4)
        cls_ = idx_ // 864
        cells11_ = {}
        for e_ in eps11_:
            for a_ in ("none", "cb"):
                rs_, ex_ = [], []
                for s_ in range(100, 105):
                    nm_ = "syn11_e%02d_%s_s%d" % (int(round(e_ * 100)), a_, s_)
                    r_ = J("runs_synth/%s/eval.json" % nm_)
                    rs_.append(r_)
                    p_ = os.path.join(G, "runs_synth", nm_, "codes.npy")
                    if r_ is not None and os.path.exists(p_):
                        _, m_ = np.unique(np.load(p_).astype(np.int64), return_inverse=True)
                        tab_ = np.zeros((m_.max() + 1, 6))
                        np.add.at(tab_, (m_, cls_), 1.0)
                        q_ = tab_ / tab_.sum()
                        qm_, qf_ = q_.sum(1, keepdims=True), q_.sum(0, keepdims=True)
                        nz_ = q_ > 0
                        ex_.append(float((q_[nz_] * np.log2(q_[nz_] / (qm_ @ qf_)[nz_])).sum() / np.log2(6)))
                if all(r_ is not None for r_ in rs_):
                    cells11_[(e_, a_)] = dict(phi=np.array([r_["word"]["mi_frac"]["shape"] for r_ in rs_]), col=np.array([r_["word"]["mi_frac"]["colour"] for r_ in rs_]),
                                             pre=[(r_.get("pretrain") or {}).get("agents") or {} for r_ in rs_], exact=float(np.mean(ex_)) if len(ex_) == 5 else None)
        bad_cb_ = [e_ for e_ in eps11_ if (e_, "cb") in cells11_ and not all(all(g_ in pr_ and pr_[g_]["before"]["shape"] <= 1.0 and pr_[g_]["after"]["shape"] >= 2.0 for g_ in ("sender", "receiver")) for pr_ in cells11_[(e_, "cb")]["pre"])]
        st_ = {}
        m_ = lambda e_, a_, k_="phi": float(np.mean(cells11_[(e_, a_)][k_]))
        if all((e_, "cb") in cells11_ for e_ in eps11_):
            check("E11-0: number of cb cells that fail the manipulation", float(len(bad_cb_)), float(len(stored_e2(e11, "E11-0", "failed_eps") or [])), 0)
            st_["E11-0"] = not bad_cb_
        if (0.0, "none") in cells11_ and stored_e2(e11, "E11-1", "phi_c") is not None:
            check("E11-1: mean phi_c, random start, eps 0", m_(0.0, "none"), stored_e2(e11, "E11-1", "phi_c"), 1e-9)
            check("E11-1: mean colour share, random start, eps 0", m_(0.0, "none", "col"), stored_e2(e11, "E11-1", "phi_colour"), 1e-9)
            st_["E11-1"] = m_(0.0, "none") <= 0.2 and m_(0.0, "none", "col") >= 0.4
        if all((e_, "none") in cells11_ for e_ in (0.15, 0.3)) and stored_e2(e11, "E11-2", "phi_c") is not None:
            for e_ in (0.15, 0.3):
                check("E11-2: mean phi_c, random start, eps %s" % e_, m_(e_, "none"), stored_e2(e11, "E11-2", "phi_c", str(e_)), 1e-9)
            st_["E11-2"] = all(m_(e_, "none") <= 0.2 for e_ in (0.15, 0.3))
        for rule_, e_, fn_ in (("E11-3", 0.45, lambda x_: x_ < 0.5), ("E11-4", 0.9, lambda x_: x_ >= 0.5)):
            if (e_, "none") in cells11_ and stored_e2(e11, rule_, "phi_c") is not None:
                check("%s: mean phi_c, random start, eps %s" % (rule_, e_), m_(e_, "none"), stored_e2(e11, rule_, "phi_c"), 1e-9)
                st_[rule_] = fn_(m_(e_, "none"))
        if all((e_, "none") in cells11_ for e_ in eps11_) and stored_e2(e11, "E11-5", "largest_drop") is not None:
            means_ = [m_(e_, "none") for e_ in eps11_]
            drop_ = max(a_ - b_ for a_, b_ in zip(means_, means_[1:]))
            check("E11-5: largest drop of the mean phi_c along the grid", drop_, stored_e2(e11, "E11-5", "largest_drop"), 1e-9)
            st_["E11-5"] = drop_ <= 0.1
        if (0.3, "cb") in cells11_ and (0.3, "none") in cells11_ and stored_e2(e11, "E11-6", "mean") is not None:
            d_ = cells11_[(0.3, "cb")]["phi"] - cells11_[(0.3, "none")]["phi"]
            check("E11-6: mean paired phi_c, cb - none, eps 0.3", float(d_.mean()), stored_e2(e11, "E11-6", "mean"), 1e-9)
            half_ = student_t.ppf(0.975, 4) * d_.std(ddof=1) / np.sqrt(5)
            st_["E11-6"] = d_.mean() >= 0.2 and d_.mean() - half_ > 0
        if all((e_, a_) in cells11_ for e_ in eps11_ for a_ in ("none", "cb")):
            for a_ in ("none", "cb"):
                first_ = next((e_ for e_ in eps11_ if m_(e_, a_) >= 0.5), float("inf"))
                got_ = stored_e2(e11, "E11-D", "eps50_%s" % a_)
                check("E11: eps50 of %s" % a_, min(first_, 9.0), None if got_ is None else min(float(got_), 9.0), 1e-12)
            st_["E11-7"] = next((e_ for e_ in eps11_ if m_(e_, "cb") >= 0.5), float("inf")) < next((e_ for e_ in eps11_ if m_(e_, "none") >= 0.5), float("inf"))
        for rule_, ok_ in sorted(st_.items()):
            stored_status_ = stored_e2(e11, rule_, "status")
            if stored_status_ in ("SUPPORTED", "REFUTED"):
                check("%s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(stored_status_ == "SUPPORTED"), 0)
        for (e_, a_), c_ in sorted(cells11_.items()):
            got_ = stored_e2(e11, "E11-D", "cells", "e%.2f_%s" % (e_, a_), "exact_class")
            if c_["exact"] is not None and got_ is not None:
                check("E11-D: exact class share, %s eps %.2f" % (a_, e_), c_["exact"], got_, 1e-9)

    # ---- block LG (longitudinal snapshots, registered 2026-11-28; written before any LG run): own ARI and own binning / mutual information on the raw codes (lg_codes.npz), own intervals and statuses
    lg = J("runs_core/lg_verdict.json")
    if lg is not None:
        npz_ = os.path.join(G, "runs_core", "stability", "lg_codes.npz")
        codes_ = np.load(npz_) if os.path.exists(npz_) else None
        if codes_ is None:
            lines.append("SKIP      LG: runs_core/stability/lg_codes.npz is missing, the raw-code checks are not run")

        def nm_lg(arm_, s_):
            return "lg_V128_%s_s%d" % (arm_, s_)

        def seeds_lg(arm_):
            return range(5, 10) if arm_ in ("FFr", "CCr", "FCr", "CFr") else range(3)

        def comb2_(x_):
            return x_ * (x_ - 1.0) / 2.0

        def ari_lg(a_, b_):
            ua_, ia_ = np.unique(a_, return_inverse=True)
            ub_, ib_ = np.unique(b_, return_inverse=True)
            tab_ = np.bincount(ia_ * len(ub_) + ib_, minlength=len(ua_) * len(ub_)).reshape(len(ua_), len(ub_)).astype(float)
            sij_, si_, sj_, n_ = comb2_(tab_).sum(), comb2_(tab_.sum(1)).sum(), comb2_(tab_.sum(0)).sum(), comb2_(float(len(a_)))
            exp_ = si_ * sj_ / n_
            return float((sij_ - exp_) / (0.5 * (si_ + sj_) - exp_))

        def excess_lg(sym_, value_, bins_=5, perm_=20):
            import torch                                                    # only for the permutation stream (the audit shuffles with torch.Generator seed 0)
            _, w_ = np.unique(sym_, return_inverse=True)
            ranks_ = np.argsort(np.argsort(value_, kind="stable"), kind="stable")
            lab_ = np.minimum(ranks_ * bins_ // len(value_), bins_ - 1)
            k_ = int(w_.max()) + 1

            def mi_(l_):
                p_ = np.bincount(w_ * bins_ + l_, minlength=k_ * bins_).reshape(k_, bins_) / float(len(l_))
                px_, py_ = p_.sum(1, keepdims=True), p_.sum(0, keepdims=True)
                nz_ = p_ > 0
                return float((p_[nz_] * np.log2(p_[nz_] / (px_ @ py_)[nz_])).sum())

            gen_ = torch.Generator().manual_seed(0)
            null_ = [mi_(lab_[torch.randperm(len(lab_), generator=gen_).numpy()]) for _ in range(perm_)]
            return mi_(lab_) - float(np.mean(null_))

        def ivl_lg(x_):
            x_ = np.asarray(x_, float)
            h_ = student_t.ppf(0.975, len(x_) - 1) * x_.std(ddof=1) / np.sqrt(len(x_))
            return float(x_.mean()), float(x_.mean() - h_), float(x_.mean() + h_)

        def used_lg(run_):
            try:
                rows_ = [x_ for x_ in csv.DictReader(open(os.path.join(G, "runs", run_, "metrics.csv"))) if x_.get("used")]
            except OSError:
                return None
            return float(rows_[-1]["used"]) if rows_ and rows_[-1]["epoch"] == "99" else None

        st_lg = {}
        rep_ok_, rep_all_ = True, True
        for arm_, ref_ in (("FF", "V128_s%d"), ("CC", "crop_V128_s%d")):
            new_p, old_p = [sender_probe(nm_lg(arm_, s_)) for s_ in range(3)], [sender_probe(ref_ % s_) for s_ in range(3)]
            new_u, old_u = [used_lg(nm_lg(arm_, s_)) for s_ in range(3)], [used_lg(ref_ % s_) for s_ in range(3)]
            if any(x_ is None for x_ in new_p + old_p + new_u + old_u):
                rep_all_ = False
                continue
            dp_, du_ = float(np.mean(new_p) - np.mean(old_p)), float(np.mean(new_u) - np.mean(old_u))
            check("LG0 %s: mean probe minus the reference's (points)" % arm_, dp_, stored_e2(lg, "LG0", "cells", arm_, "probe_diff"), 1e-9)
            check("LG0 %s: mean symbols used minus the reference's" % arm_, du_, stored_e2(lg, "LG0", "cells", arm_, "used_diff"), 1e-9)
            rep_ok_ = rep_ok_ and abs(dp_) <= 1.0 and abs(du_) <= 5.0
        if rep_all_:
            st_lg["LG0"] = rep_ok_
        if codes_ is not None:
            for rule_, arm_, a_, b_, thr_ in (("LG1", "FFr", "25", "26", 0.5), ("LG2", "CCr", "25", "26", 0.5), ("LG3", "full_b0.3", "50", "final", 0.3)):
                keys_ = [("%s:%s" % (nm_lg(arm_, s_), a_), "%s:%s" % (nm_lg(arm_, s_), b_)) for s_ in seeds_lg(arm_)]
                if all(k1_ in codes_ and k2_ in codes_ for k1_, k2_ in keys_):
                    vals_ = [ari_lg(codes_[k1_], codes_[k2_]) for k1_, k2_ in keys_]
                    check("%s: mean ARI between epochs %s and %s, own ARI on the raw codes" % (rule_, a_, b_), float(np.mean(vals_)), stored_e2(lg, rule_, "mean"), 1e-9)
                    st_lg[rule_] = np.mean(vals_) <= thr_
            sat_ = codes_["saturation"]
            ex_ = {}
            have_torch_ = importlib.util.find_spec("torch") is not None
            if not have_torch_:
                print("SKIPPED   block LG, rules LG4 to LG6 (the saturation information): the audit reproduces the permutation null with torch's random number stream (pip install -r requirements-full.txt)")
                skipped.append("rules LG4 to LG6")
            for arm_ in ("FFr", "CCr", "FCr", "CFr"):
                if have_torch_ and all("%s:%s" % (nm_lg(arm_, s_), e_) in codes_ for s_ in range(5, 10) for e_ in ("50", "final")):
                    ex_[arm_] = {e_: [excess_lg(codes_["%s:%s" % (nm_lg(arm_, s_), e_)], sat_) for s_ in range(5, 10)] for e_ in ("50", "final")}
                    ex_[arm_]["used"] = {e_: [len(np.unique(codes_["%s:%s" % (nm_lg(arm_, s_), e_)])) for s_ in range(5, 10)] for e_ in ("50", "final")}
                    for i_, s_ in enumerate(range(5, 10)):
                        aud_ = J("runs_core/stability/%s.json" % nm_lg(arm_, s_))
                        for e_ in ("50", "final"):
                            check("LG %s s%d: saturation information at %s, own binning and MI (bit)" % (arm_, s_, e_), ex_[arm_][e_][i_], stored_e2(aud_, "per_checkpoint", e_, "excess_mi_bits", "saturation"), 0.01)
                            check("LG %s s%d: symbols used at %s, distinct raw codes" % (arm_, s_, e_), float(ex_[arm_]["used"][e_][i_]), stored_e2(aud_, "per_checkpoint", e_, "used"), 0)
            if all(a_ in ex_ for a_ in ("FCr", "CFr", "CCr")):
                keep_ok_ = all(np.mean(np.abs(np.array(ex_[a_]["used"]["final"]) - np.array(ex_[a_]["used"]["50"]))) <= 3.0 for a_ in ("FCr", "CFr"))
                gm_, glo_, _ = ivl_lg(np.array(ex_["FCr"]["used"]["final"], float) - np.array(ex_["CCr"]["used"]["final"], float))
                check("LG4: symbols used at the end, FCr - CCr", gm_, stored_e2(lg, "LG4", "gap_mean"), 1e-9)
                st_lg["LG4"] = keep_ok_ and gm_ >= 10.0 and glo_ > 0
            for rule_, arm_, ctrl_, thr_ in (("LG5", "FCr", "FFr", 0.15), ("LG6", "CFr", "CCr", -0.10)):
                if arm_ in ex_ and ctrl_ in ex_:
                    d_ = np.array(ex_[arm_]["final"]) - np.array(ex_[arm_]["50"])
                    c_ = np.array(ex_[ctrl_]["final"]) - np.array(ex_[ctrl_]["50"])
                    wm_, wlo_, whi_ = ivl_lg(d_)
                    dm_, dlo_, dhi_ = ivl_lg(d_ - c_)
                    check("%s: within-run change of the saturation information, own (bit)" % rule_, wm_, stored_e2(lg, rule_, "within"), 0.01)
                    check("%s: difference in differences, own (bit)" % rule_, dm_, stored_e2(lg, rule_, "did"), 0.01)
                    st_lg[rule_] = (wm_ >= thr_ and wlo_ > 0 and dm_ >= thr_ and dlo_ > 0) if thr_ > 0 else (wm_ <= thr_ and whi_ < 0 and dm_ <= thr_ and dhi_ < 0)
        rise_ = []
        for s_ in range(5, 10):
            aud_ = J("runs_core/stability/%s.json" % nm_lg("CFr", s_))
            p50_, pf_ = stored_e2(aud_, "per_checkpoint", "50", "probe", "linear_acc"), sender_probe(nm_lg("CFr", s_))
            rise_.append(None if (p50_ is None or pf_ is None) else pf_ - 100.0 * p50_)
        floors_ = [sender_probe("floor_s%d" % s_) for s_ in range(5)]
        if all(x_ is not None for x_ in rise_ + floors_):
            rm_, rlo_, _ = ivl_lg(rise_)
            above_ = float(np.mean([sender_probe(nm_lg("CFr", s_)) for s_ in range(5, 10)]) - np.mean(floors_))
            check("LG7: mean rise of the probe from epoch 50 to the end in CFr (points)", rm_, stored_e2(lg, "LG7", "rise"), 1e-9)
            check("LG7: mean final probe above the untrained backbones (points)", above_, stored_e2(lg, "LG7", "above_untrained"), 1e-9)
            st_lg["LG7"] = rm_ >= 5.0 and rlo_ > 0 and above_ >= 5.0
        for rule_, ok_ in sorted(st_lg.items()):
            stored_status_ = stored_e2(lg, rule_, "status")
            if stored_status_ in ("SUPPORTED", "REFUTED"):
                check("%s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(stored_status_ == "SUPPORTED"), 0)

    # ---- blocks E12 (how the codebook is filled; seeds 110-114) and E13 (g on a held-out configuration; seeds 120-124), registered 2026-11-28; written before any E12 or E13 run.  Independent of game/: the
    # state index is decoded here (mixed radix, shape slowest: shape 6, colour 8, position 9, size 3, background 4), shares come from two-way count tables and g from a dynamic programme.
    e12, e13 = J("runs_core/synth12_verdict.json"), J("runs_core/synth13_verdict.json")
    if e12 is not None or e13 is not None:
        ix_ = np.arange(6 * 8 * 9 * 3 * 4)
        fc_ = {"shape": ix_ // 864, "colour": (ix_ // 108) % 8, "pos": (ix_ // 12) % 9, "scale": (ix_ // 4) % 3, "bg": ix_ % 4}

        def share12(codes_, f_):
            _, m_ = np.unique(codes_, return_inverse=True)
            tab_ = np.zeros((m_.max() + 1, fc_[f_].max() + 1))
            np.add.at(tab_, (m_, fc_[f_]), 1.0)
            p_ = tab_ / tab_.sum()
            pm_, pf_ = p_.sum(1, keepdims=True), p_.sum(0, keepdims=True)
            nz_ = p_ > 0
            return float((p_[nz_] * np.log2(p_[nz_] / (pm_ @ pf_)[nz_])).sum() / np.log2(tab_.shape[1]))

        def ent12(codes_):
            _, c_ = np.unique(codes_, return_counts=True)
            q_ = c_ / c_.sum()
            return float(-(q_ * np.log2(q_)).sum())

        splits_ = [None, 0.0]          # best class entropy of one competitor state split into n symbols, by enumeration of the partitions of the six classes
        for n_ in range(2, 7):
            best_ = 0.0
            def rec_(left_, parts_, top_, cur_):
                nonlocal best_
                if parts_ == 0:
                    if left_ == 0:
                        best_ = max(best_, -sum(c_ / 6 * np.log2(c_ / 6) for c_ in cur_ if c_))
                    return
                for a_ in range(min(left_, top_), -1, -1):
                    rec_(left_ - a_, parts_ - 1, a_, cur_ + [a_])
            rec_(6, n_, 6, [])
            splits_.append(best_)
        memo12_ = {}

        def g12(n_, sc_):
            if n_ < sc_:
                return 0.0
            if (n_, sc_) not in memo12_:
                dp_ = np.full(n_ + 1, -np.inf)
                dp_[0] = 0.0
                for _st in range(sc_):
                    new_ = np.full(n_ + 1, -np.inf)
                    for u_ in range(n_ + 1):
                        if dp_[u_] > -np.inf:
                            for c_ in range(1, min(6, n_ - u_) + 1):
                                new_[u_ + c_] = max(new_[u_ + c_], dp_[u_] + splits_[c_])
                    dp_ = new_
                memo12_[(n_, sc_)] = float(dp_.max() / sc_ / np.log2(6))
            return memo12_[(n_, sc_)]

        def run12(nm_):
            r_ = J("runs_synth/%s/eval.json" % nm_)
            try:
                a_ = np.load(os.path.join(G, "runs_synth", nm_, "codes.npy")).astype(np.int64)
            except OSError:
                return None
            if r_ is None:
                return None
            k_ = len(set(a_.tolist()))
            return {"k": k_, "perp": 2.0 ** ent12(a_), "share": share12(a_, "shape"), "col": share12(a_, "colour"), "scale": share12(a_, "scale"), "B": r_["sender"]["shape"]["bits"]}

        def ci12(d_):
            d_ = np.asarray(d_, float)
            h_ = student_t.ppf(0.975, len(d_) - 1) * d_.std(ddof=1) / np.sqrt(len(d_))
            return float(d_.mean()), float(d_.mean() - h_), float(d_.mean() + h_)

        def status12(v_, rule_, ok_):
            got_ = stored_e2(v_, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("%s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

    if e12 is not None:
        V12_ = {"d4c": 128, "d4x": 128, "e60": 8}
        arms_ = sorted({k_.split("_", 1)[1] for k_ in stored_e2(e12, "E12-D", "cells") or {}})
        C12_ = {}
        for cell_, V_ in V12_.items():
            for arm_ in arms_:
                if arm_ == "P1" and cell_ != "d4c":
                    continue
                rows_ = [run12("syn12_%s_%s_s%d" % (cell_, arm_, s_)) for s_ in range(110, 115)]
                if all(x_ is not None for x_ in rows_):
                    C12_[(cell_, arm_)] = rows_
        passed_ = {}
        for (cell_, arm_), rows_ in C12_.items():
            if arm_ == "B" or (cell_, "B") not in C12_:
                continue
            pb_ = float(np.mean([x_["perp"] for x_ in C12_[(cell_, "B")]]))
            pa_ = float(np.mean([x_["perp"] for x_ in rows_]))
            passed_[(cell_, arm_)] = pa_ >= pb_ + 0.35 * (V12_[cell_] - pb_)
            check("E12 manipulation: mean perplexity, %s %s" % (cell_, arm_), pa_, stored_e2(e12, "E12-D", "manipulation", "%s_%s" % (cell_, arm_), "perplexity_arm"), 1e-6)
        for (cell_, arm_), rows_ in sorted(C12_.items()):
            got_ = stored_e2(e12, "E12-D", "cells", "%s_%s" % (cell_, arm_), "phi_c")
            if got_ is not None:
                check("E12-D: mean exact class share, %s %s" % (cell_, arm_), float(np.mean([x_["share"] for x_ in rows_])), got_, 1e-9)
                check("E12-D: mean class bits, %s %s" % (cell_, arm_), float(np.mean([x_["B"] for x_ in rows_])), stored_e2(e12, "E12-D", "cells", "%s_%s" % (cell_, arm_), "B"), 1e-9)
        if "E12-5" in e12 and ("e60", "R") in C12_ and ("e60", "P3") in C12_:
            if stored_e2(e12, "E12-5", "status") == "VOID":
                check("E12-5: void because R or P3 failed the manipulation in e60 (1 = failed)", float(not (passed_.get(("e60", "R"), True) and passed_.get(("e60", "P3"), True))), 1.0, 0)
            else:
                m_, lo_, _ = ci12([(x_["share"] - y_["share"]) * np.log2(6) for x_, y_ in zip(C12_[("e60", "R")], C12_[("e60", "P3")])])
                check("E12-5: mean paired I(M; class), R - P3 (e60, bit)", m_, stored_e2(e12, "E12-5", "mean"), 1e-9)
                status12(e12, "E12-5", m_ >= 0.15 and lo_ > 0)
        for rule_ in sorted(k_ for k_ in e12 if k_.startswith("E12-") and k_ not in ("E12-D", "E12-5")):
            kind_, arm_ = rule_[4], rule_[5:]
            if kind_ == "0":
                keys_ = [(c_, arm_) for c_ in V12_]
                if all(k_ in passed_ for k_ in keys_):
                    status12(e12, rule_, all(passed_[k_] for k_ in keys_))
                continue
            cell_ = {"1": "d4c", "2": "d4c", "3": "d4x", "4": "e60"}[kind_]
            if (cell_, arm_) not in C12_ or (cell_, "B") not in C12_:
                continue
            if stored_e2(e12, rule_, "status") == "VOID":
                check("%s: void because the arm failed the manipulation there (1 = failed)" % rule_, float(not passed_.get((cell_, arm_), True)), 1.0, 0)
                continue
            a_, b_ = C12_[(cell_, arm_)], C12_[(cell_, "B")]
            if kind_ in ("1", "3"):
                m_, lo_, _ = ci12([x_["B"] - y_["B"] for x_, y_ in zip(a_, b_)])
                check("%s: mean paired class bits, %s - B (%s)" % (rule_, arm_, cell_), m_, stored_e2(e12, rule_, "mean"), 1e-9)
                status12(e12, rule_, (m_ >= 0.5 and lo_ > 0) if kind_ == "1" else m_ <= 0.15)
            elif kind_ == "2":
                gap_ = float(np.mean([abs(x_["share"] - g12(x_["k"], 72)) for x_ in a_]))
                check("%s: mean |share - g72(k)|, d4c %s" % (rule_, arm_), gap_, stored_e2(e12, rule_, "mean_abs_gap"), 1e-9)
                status12(e12, rule_, gap_ <= 0.08)
            else:
                m_, lo_, _ = ci12([(x_["share"] - y_["share"]) * np.log2(6) for x_, y_ in zip(a_, b_)])
                check("%s: mean paired I(M; class), %s - B (e60, bit)" % (rule_, arm_), m_, stored_e2(e12, rule_, "mean"), 1e-9)
                status12(e12, rule_, m_ >= 0.25 and lo_ > 0)

    if e13 is not None:
        C13_ = {}
        for V_ in (48, 96):
            for arm_ in ("B", "R"):
                rows_ = [run12("syn13_cs_V%d_%s_s%d" % (V_, arm_, s_)) for s_ in range(120, 125)]
                if all(x_ is not None for x_ in rows_):
                    C13_[(V_, arm_)] = rows_
        for (V_, arm_), rows_ in sorted(C13_.items()):
            got_ = stored_e2(e13, "E13-D", "cells", "V%d_%s" % (V_, arm_), "phi_c")
            if got_ is not None:
                check("E13-D: mean exact class share, V=%d %s" % (V_, arm_), float(np.mean([x_["share"] for x_ in rows_])), got_, 1e-9)
                check("E13-D: mean g24 of the symbols used, V=%d %s" % (V_, arm_), float(np.mean([g12(x_["k"], 24) for x_ in rows_])), stored_e2(e13, "E13-D", "cells", "V%d_%s" % (V_, arm_), "g_all"), 1e-9)
                check("E13-D: mean size share, V=%d %s" % (V_, arm_), float(np.mean([x_["scale"] for x_ in rows_])), stored_e2(e13, "E13-D", "cells", "V%d_%s" % (V_, arm_), "scale"), 1e-9)
        if (48, "R") in C13_ and (96, "R") in C13_:
            failed_ = [V_ for V_ in (48, 96) if not all(x_["k"] >= 0.9 * V_ for x_ in C13_[(V_, "R")])]
            status12(e13, "E13-0", not failed_)
            excess_ = {}
            for rule_, V_ in (("E13-1", 48), ("E13-2", 96)):
                excess_[V_] = float(np.mean([x_["share"] - g12(x_["k"], 24) for x_ in C13_[(V_, "R")]]))
                if stored_e2(e13, rule_, "status") in ("SUPPORTED", "REFUTED"):
                    gap_ = float(np.mean([abs(x_["share"] - g12(x_["k"], 24)) for x_ in C13_[(V_, "R")]]))
                    check("%s: mean |share - g24(k)|, V=%d" % (rule_, V_), gap_, stored_e2(e13, rule_, "mean_abs_gap"), 1e-9)
                    status12(e13, rule_, gap_ <= 0.10)
            if stored_e2(e13, "E13-3", "status") in ("SUPPORTED", "REFUTED"):
                for V_ in (48, 96):
                    check("E13-3: mean share - g24(k), V=%d" % V_, excess_[V_], stored_e2(e13, "E13-3", "mean_excess", str(V_)), 1e-9)
                status12(e13, "E13-3", all(excess_[V_] >= 0.10 for V_ in (48, 96)))

    # ---- block E14 (two fillings of the codebook: backbone against word at 6,000 and 12,000 steps; seeds 130-134), registered 2026-11-28; written before any E14 run.  Independent of game/: the class and the
    # colour x position of each state are decoded here and every information is computed from a two-way count table.
    e14 = J("runs_core/synth14_verdict.json")
    if e14 is not None:
        ix14_ = np.arange(6 * 8 * 9 * 3 * 4)
        cls14_, comp14_ = ix14_ // 864, ((ix14_ // 108) % 8) * 9 + (ix14_ // 12) % 9

        def mi14(a_, b_):
            tab_ = np.zeros((a_.max() + 1, b_.max() + 1))
            np.add.at(tab_, (a_, b_), 1.0)
            p_ = tab_ / tab_.sum()
            pa_, pb_ = p_.sum(1, keepdims=True), p_.sum(0, keepdims=True)
            nz_ = p_ > 0
            return float((p_[nz_] * np.log2(p_[nz_] / (pa_ @ pb_)[nz_])).sum())

        def run14(nm_):
            r_ = J("runs_synth/%s/eval.json" % nm_)
            try:
                a_ = np.load(os.path.join(G, "runs_synth", nm_, "codes.npy")).astype(np.int64)
            except OSError:
                return None
            if r_ is None:
                return None
            _, m_ = np.unique(a_, return_inverse=True)
            q_ = np.bincount(m_) / len(m_)
            word_, bits_ = mi14(m_, cls14_), r_["sender"]["shape"]["bits"]
            return {"perplexity": float(2.0 ** -(q_ * np.log2(q_)).sum()), "I_class": word_, "I_comp": mi14(m_, comp14_), "B": bits_, "excess": bits_ - word_}

        def ci14(d_):
            d_ = np.asarray(d_, float)
            h_ = student_t.ppf(0.975, len(d_) - 1) * d_.std(ddof=1) / np.sqrt(len(d_))
            return float(d_.mean()), float(d_.mean() - h_), float(d_.mean() + h_)

        def status14(rule_, ok_):
            got_ = stored_e2(e14, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("%s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        C14_ = {}
        for T_ in (6, 12):
            for arm_ in ("B", "R", "P3"):
                rows_ = [run14("syn14_d4c_T%d_%s_s%d" % (T_, arm_, s_)) for s_ in range(130, 135)]
                if all(x_ is not None for x_ in rows_):
                    C14_[(T_, arm_)] = rows_
                    cell_ = "T%d_%s" % (T_, arm_)
                    for key_ in ("perplexity", "I_class", "I_comp", "B"):
                        check("E14-D: mean %s, %s" % (key_, cell_), float(np.mean([x_[key_] for x_ in rows_])), stored_e2(e14, "E14-D", "cells", cell_, key_), 1e-6 if key_ == "perplexity" else 1e-9)
        passed14_ = {}
        for T_, rule_ in ((6, "E14-0a"), (12, "E14-0b")):
            if not all((T_, a_) in C14_ for a_ in ("B", "R", "P3")):
                continue
            pb_ = float(np.mean([x_["perplexity"] for x_ in C14_[(T_, "B")]]))
            passed14_[T_] = all(float(np.mean([x_["perplexity"] for x_ in C14_[(T_, a_)]])) >= pb_ + 0.35 * (128 - pb_) for a_ in ("R", "P3"))
            status14(rule_, passed14_[T_])
        for rule_, T_, key_, thr_ in (("E14-1", 6, "B", 1.0), ("E14-2", 6, "excess", 0.75), ("E14-3", 12, "B", 0.75)):
            if stored_e2(e14, rule_, "status") == "VOID":
                check("%s: void because the manipulation failed at %d,000 steps (1 = failed)" % (rule_, T_), float(passed14_.get(T_) is False), 1.0, 0)
            elif (T_, "R") in C14_ and (T_, "P3") in C14_ and stored_e2(e14, rule_, "status") in ("SUPPORTED", "REFUTED"):
                m_, lo_, _ = ci14([x_[key_] - y_[key_] for x_, y_ in zip(C14_[(T_, "R")], C14_[(T_, "P3")])])
                check("%s: mean paired difference R - P3 (%s, %d,000 steps)" % (rule_, key_, T_), m_, stored_e2(e14, rule_, "mean"), 1e-9)
                status14(rule_, m_ >= thr_ and lo_ > 0)
        if stored_e2(e14, "E14-4", "status") == "VOID":
            check("E14-4: void because the manipulation failed at 12,000 steps (1 = failed)", float(passed14_.get(12) is False), 1.0, 0)
        elif (12, "P3") in C14_ and stored_e2(e14, "E14-4", "status") in ("SUPPORTED", "REFUTED"):
            m_ = float(np.mean([x_["excess"] for x_ in C14_[(12, "P3")]]))
            check("E14-4: mean excess of the Sender's class bits over the word, P3, 12,000 steps", m_, stored_e2(e14, "E14-4", "mean"), 1e-9)
            status14("E14-4", m_ <= 0.35)

    # ---- block TV (tie-breaking and vocabulary), registered before its first run.  Independent of game/tv_gate.py: pairs compared as unordered pairs directly, symbol sets from bincounts.
    tv = J("runs_core/tv_verdict.json")
    if tv is not None:
        def npz_tv(*parts):
            p_ = os.path.join(G, *parts)
            return np.load(p_, allow_pickle=False) if os.path.exists(p_) else None
        tz_, tref_ = npz_tv("runs_core", "stability", "tv_ties.npz"), npz_tv("runs_core", "stability", "lg_codes.npz")
        arms_tv_ = {"FFr": range(5, 10), "CCr": range(5, 10), "FCr": range(5, 10), "CFr": range(5, 10), "FF": range(3), "CC": range(3), "full_b0.3": range(3)}

        def status_tv(rule_, ok_):
            got_ = stored_e2(tv, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("TV %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        if tz_ is not None and tref_ is not None and stored_e2(tv, "T0", "status") in ("SUPPORTED", "REFUTED"):
            low_ = 1.0
            for a_, ss_ in arms_tv_.items():
                for s_ in ss_:
                    for e_ in ("25", "26", "50", "final"):
                        k_ = "lg_V128_%s_s%d:%s" % (a_, s_, e_)
                        low_ = min(low_, float(np.count_nonzero(tz_[k_ + ":top1"] == tref_[k_]) / len(tref_[k_])))
            check("TV T0: smallest share of images whose recomputed symbol equals the audit's", low_, stored_e2(tv, "T0", "min_agreement"), 1e-12)
            status_tv("T0", low_ >= 0.99)
            if stored_e2(tv, "T0", "status") != "SUPPORTED":
                for rule_ in ("T1", "T2", "T3", "T4"):
                    check("TV %s: void because T0 failed (1 = failed)" % rule_, float(low_ < 0.99), 1.0, 0)
            else:
                med_ = {a_: float(np.mean([np.median(tz_["lg_V128_%s_s%d:25:gap" % (a_, s_)].astype(np.float64)) for s_ in ss_])) for a_, ss_ in arms_tv_.items()}
                for a_ in med_:
                    check("TV T1: mean of the runs' median gaps after epoch 25, %s" % a_, med_[a_], stored_e2(tv, "T1", "arm_mean_median_gap", a_), 1e-9)
                status_tv("T1", all(m_ <= 0.01 for m_ in med_.values()))
                ru_, diff_, ratio_ = {}, {}, {}
                for a_ in ("FFr", "CCr"):
                    ru_[a_], diff_[a_], ratio_[a_] = [], [], []
                    for s_ in arms_tv_[a_]:
                        pre_ = "lg_V128_%s_s%d:" % (a_, s_)
                        x1_, x2_ = tz_[pre_ + "25:top1"].astype(int), tz_[pre_ + "25:top2"].astype(int)
                        y1_, y2_ = tz_[pre_ + "26:top1"].astype(int), tz_[pre_ + "26:top2"].astype(int)
                        moved_ = x1_ != y1_
                        ru_[a_].append(float(np.count_nonzero(moved_ & (y1_ == x2_)) / max(1, np.count_nonzero(moved_))))
                        same_pair_ = ((x1_ == y1_) & (x2_ == y2_)) | ((x1_ == y2_) & (x2_ == y1_))
                        diff_[a_].append(float(same_pair_.mean() - (~moved_).mean()))
                        order_ = np.argsort(tz_[pre_ + "25:gap"], kind="mergesort")
                        quarter_ = len(order_) // 4
                        small_, large_ = moved_[order_[:quarter_]].mean(), moved_[order_[3 * quarter_:4 * quarter_]].mean()
                        ratio_[a_].append(float(large_ / small_) if small_ > 0 else (1.0 if large_ == 0 else float("inf")))
                    check("TV T2: runner-up share among changed images, %s" % a_, float(np.mean(ru_[a_])), stored_e2(tv, "T2", "runner_up_share", a_), 1e-9)
                    check("TV T3: mean same-pair minus same-top, %s" % a_, float(np.mean(diff_[a_])), stored_e2(tv, "T3", "arms", a_, "mean"), 1e-9)
                    check("TV T4: mean ratio of change, largest over smallest gap quarter, %s" % a_, float(np.mean(ratio_[a_])), stored_e2(tv, "T4", "ratio_top_bottom", a_), 1e-9)
                status_tv("T2", all(np.mean(ru_[a_]) >= 0.5 for a_ in ("FFr", "CCr")))
                ok3_ = True
                for a_ in ("FFr", "CCr"):
                    d_ = np.asarray(diff_[a_])
                    lo_ = d_.mean() - student_t.ppf(0.975, len(d_) - 1) * d_.std(ddof=1) / np.sqrt(len(d_))
                    ok3_ = ok3_ and bool(d_.mean() >= 0.15 and lo_ > 0)
                status_tv("T3", ok3_)
                status_tv("T4", all(np.mean(ratio_[a_]) <= 0.8 for a_ in ("FFr", "CCr")))

        def present_tv(codes_):
            return np.bincount(codes_.astype(np.int64).ravel(), minlength=128) > 0

        topt_ = npz_tv("runs_core", "stability", "tv_opt_codes.npz")
        if topt_ is not None and stored_e2(tv, "V1", "status") in ("SUPPORTED", "REFUTED"):
            worst_ = 0
            for r_ in ("opt_V128_full_s0", "opt_V128_full_s1", "opt_V128_crop_s0", "opt_V128_crop_s1"):
                early_ = present_tv(topt_[r_ + ":20"])
                later_ = present_tv(topt_[r_ + ":50"]) | present_tv(topt_[r_ + ":100"]) | present_tv(topt_[r_ + ":final"])
                new_ = int(np.count_nonzero(later_ & ~early_))
                check("TV V1: symbols new after epoch 20, %s" % r_, float(new_), float(stored_e2(tv, "V1", "new_after_epoch_20", r_)), 0)
                worst_ = max(worst_, new_)
            status_tv("V1", worst_ == 0)
        if stored_e2(tv, "V2", "status") in ("SUPPORTED", "REFUTED"):
            names_ = (["syn12_%s_B_s%d" % (c_, s_) for c_ in ("d4c", "d4x", "e60") for s_ in range(110, 115)] + ["syn13_cs_V%d_B_s%d" % (v_, s_) for v_ in (48, 96) for s_ in range(120, 125)]
                      + ["syn14_d4c_T%d_B_s%d" % (t_, s_) for t_ in (6, 12) for s_ in range(130, 135)])
            none_, new_total_, used_total_ = 0, 0, 0
            for n_ in names_:
                early_ = present_tv(npz_tv("runs_synth", n_, "codes_dyn.npz")["s1000"])
                end_ = present_tv(np.load(os.path.join(G, "runs_synth", n_, "codes.npy")))
                new_ = int(np.count_nonzero(end_ & ~early_))
                none_, new_total_, used_total_ = none_ + (new_ == 0), new_total_ + new_, used_total_ + int(end_.sum())
            check("TV V2: runs without a new symbol after step 1,000", float(none_), float(stored_e2(tv, "V2", "runs_without_new")), 0)
            check("TV V2: new symbols over symbols used at the end", new_total_ / used_total_, stored_e2(tv, "V2", "new_share"), 1e-12)
            status_tv("V2", none_ >= 0.9 * len(names_) and new_total_ <= 0.02 * used_total_)

    # ---- block XT (cross-time play), registered before its first run.  Independent of game/xt_gate.py: scores as candidates x messages, translation by counting pairs, accuracies from hit lists.
    xt = J("runs_core/xt_verdict.json")
    xt_path_ = os.path.join(G, "runs_core", "stability", "xt_raw.npz")
    if xt is not None and os.path.exists(xt_path_) and stored_e2(xt, "XT0", "status") in ("SUPPORTED", "REFUTED"):
        zx_ = np.load(xt_path_, allow_pickle=False)
        arms_xt_ = {"FFr": range(5, 10), "CCr": range(5, 10), "FCr": range(5, 10), "CFr": range(5, 10), "FF": range(3), "CC": range(3)}
        blocks_ = [row_[i_ * 128:(i_ + 1) * 128] for row_ in zx_["perms"].astype(int) for i_ in range(len(row_) // 128)]
        targets_ = np.concatenate(blocks_)

        def heard_xt(run_, b_):
            rep_ = zx_["%s:z:%s" % (run_, b_)].astype(float)
            rep_ = rep_ / np.sqrt((rep_ ** 2).sum(1))[:, None]
            return rep_, zx_["%s:E:%s" % (run_, b_)].astype(float)

        def right_xt(words_, rep_, emb_):
            """one boolean per trial, in the order of targets_"""
            msg_ = emb_[:, words_].T
            out_ = []
            for blk_ in blocks_:
                scores_ = rep_[blk_] @ msg_[blk_].T
                out_.append(scores_.argmax(axis=0) == np.arange(128))
            return np.concatenate(out_)

        def share_xt(ok_, keep_=None):
            ok_ = ok_ if keep_ is None else ok_[keep_[targets_]]
            return float(ok_.sum()) / len(ok_)

        def renamed_xt(from_, to_):
            counts_ = {}
            for x_, y_ in zip(from_.tolist(), to_.tolist()):
                counts_[(x_, y_)] = counts_.get((x_, y_), 0) + 1
            table_ = {}
            for (x_, y_), n_ in sorted(counts_.items()):
                if x_ not in table_ or n_ > table_[x_][1]:
                    table_[x_] = (y_, n_)
            return np.array([table_[x_][0] for x_ in from_.tolist()])

        def code_xt(run_, a_):
            return zx_["%s:codes:%s" % (run_, a_)].astype(int)

        chance_ = 1.0 / 128
        worst_, per_ = 0.0, {}
        for a_, ss_ in arms_xt_.items():
            for s_ in ss_:
                run_ = "lg_V128_%s_s%d" % (a_, s_)
                h26_, hf_ = heard_xt(run_, "26"), heard_xt(run_, "final")
                own26_, ownf_ = right_xt(code_xt(run_, "26"), *h26_), right_xt(code_xt(run_, "final"), *hf_)
                w26_, wf_ = share_xt(own26_), share_xt(ownf_)
                worst_ = max(worst_, abs(w26_ - float(zx_["%s:audit_acc:26" % run_])), abs(wf_ - float(zx_["%s:audit_acc:final" % run_])))
                moved_ = code_xt(run_, "25") != code_xt(run_, "26")
                cross_ = right_xt(code_xt(run_, "25"), *h26_)
                strangers_ = [(share_xt(right_xt(renamed_xt(code_xt("lg_V128_%s_s%d" % (a_, o_), "25"), code_xt(run_, "final")), *hf_)) - chance_) / (wf_ - chance_) for o_ in ss_ if o_ != s_]
                per_[run_] = {"changed": (share_xt(cross_, moved_) - chance_) / (share_xt(own26_, moved_) - chance_),
                              "last": (share_xt(right_xt(code_xt(run_, "99"), *hf_)) - chance_) / (wf_ - chance_),
                              "far": (share_xt(right_xt(code_xt(run_, "25"), *hf_)) - chance_) / (wf_ - chance_),
                              "kin": (share_xt(right_xt(renamed_xt(code_xt(run_, "25"), code_xt(run_, "final")), *hf_)) - chance_) / (wf_ - chance_) - float(np.mean(strangers_))}
        # the strangers of the weight-0.3 arm are not used by any rule; its W is part of the pipeline check
        for s_ in range(3):
            run_ = "lg_V128_full_b0.3_s%d" % s_
            for b_ in ("26", "final"):
                worst_ = max(worst_, abs(share_xt(right_xt(code_xt(run_, b_), *heard_xt(run_, b_))) - float(zx_["%s:audit_acc:%s" % (run_, b_)])))
        check("XT XT0: largest |within-time accuracy - the audit's| over the runs and listeners", worst_, stored_e2(xt, "XT0", "largest_difference"), 1e-6)

        def status_xt(rule_, ok_):
            got_ = stored_e2(xt, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("XT %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        status_xt("XT0", worst_ <= 0.002)
        if stored_e2(xt, "XT0", "status") != "SUPPORTED":
            for rule_ in ("XT1", "XT2", "XT3", "XT4", "XT5"):
                check("XT %s: void because XT0 failed (1 = failed)" % rule_, float(worst_ > 0.002), 1.0, 0)
        else:
            for rule_, key_, test_ in (("XT1", "changed", lambda m_: m_ >= 0.25), ("XT2", "changed", lambda m_: m_ <= 0.75), ("XT3", "last", lambda m_: m_ >= 0.9), ("XT4", "far", lambda m_: m_ <= 0.25)):
                if stored_e2(xt, rule_, "status") in ("SUPPORTED", "REFUTED"):
                    means_ = {a_: float(np.mean([per_["lg_V128_%s_s%d" % (a_, s_)][key_] for s_ in ss_])) for a_, ss_ in arms_xt_.items()}
                    for a_ in means_:
                        check("XT %s: arm mean, %s" % (rule_, a_), means_[a_], stored_e2(xt, rule_, "arm_means", a_), 1e-6)
                    status_xt(rule_, all(test_(m_) for m_ in means_.values()))
            if stored_e2(xt, "XT5", "status") in ("SUPPORTED", "REFUTED"):
                d_ = np.array([v_["kin"] for v_ in per_.values()])
                lo_ = d_.mean() - student_t.ppf(0.975, len(d_) - 1) * d_.std(ddof=1) / np.sqrt(len(d_))
                check("XT XT5: mean own-run minus strangers' floor", float(d_.mean()), stored_e2(xt, "XT5", "mean"), 1e-6)
                check("XT XT5: lower end of its 95% interval", float(lo_), stored_e2(xt, "XT5", "ci95")[0], 1e-6)
                status_xt("XT5", d_.mean() >= 0.05 and lo_ > 0)

    # ---- block BT (timing of the usage-balance weight), registered before its first run.  Independent of game/bt_gate.py and cb_gate.py: its own csv reader, symbol sets with numpy set operations.
    bt = J("runs_core/bt_verdict.json")
    if bt is not None:
        bt_codes_path_ = os.path.join(G, "runs_core", "stability", "bt_codes.npz")
        zb_ = np.load(bt_codes_path_, allow_pickle=False) if os.path.exists(bt_codes_path_) else None

        def metric_bt(run_, key_):
            path_ = os.path.join(G, "runs", run_, "metrics.csv")
            if not os.path.exists(path_):
                return {}
            with open(path_) as f_:
                return {int(row_["epoch"]): float(row_[key_]) for row_ in csv.DictReader(f_) if row_.get(key_)}

        def u_bt(run_, after_):
            return metric_bt(run_, "used").get(after_ - 1)

        def ci_bt(x_):
            x_ = np.asarray(x_, float)
            h_ = student_t.ppf(0.975, len(x_) - 1) * x_.std(ddof=1) / np.sqrt(len(x_))
            return float(x_.mean()), float(x_.mean() - h_), float(x_.mean() + h_)

        def status_bt(rule_, ok_):
            got_ = stored_e2(bt, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("BT %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        names_bt_ = {(arm_, pol_): ["bt_V128_%s_%s_s%d" % (pol_, arm_, s_) for s_ in range(5)] for arm_ in ("ep", "lp") for pol_ in ("full", "crop")}
        u5_ = {k_: [u_bt(r_, 5) for r_ in rs_] for k_, rs_ in names_bt_.items()}
        passed_ = {}
        for rule_, arm_, ok_ in (("BT0a", "ep", lambda pol_, u_: u_ >= 96), ("BT0b", "lp", lambda pol_, u_: u_ <= {"full": 60, "crop": 40}[pol_])):
            vals_ = [(pol_, u_) for pol_ in ("full", "crop") for u_ in u5_[(arm_, pol_)]]
            if all(u_ is not None for _, u_ in vals_):
                passed_[rule_] = all(ok_(p_, u_) for p_, u_ in vals_)
                status_bt(rule_, passed_[rule_])
        need_ = {"BT1": "BT0b", "BT2": "BT0b", "BT3": "BT0a", "BT4": "BT0a", "BT5": "BT0b", "BT6": "BT0a", "BT7": "BT0b", "BT8": "BT0a"}
        for rule_, prereq_ in need_.items():
            if stored_e2(bt, rule_, "status") == "VOID":
                check("BT %s: void because %s failed (1 = failed)" % (rule_, prereq_), float(passed_.get(prereq_) is False), 1.0, 0)

        ref_bt_ = {(pol_, w_): [pre_ % s_ for s_ in range(5)] for pol_, w_, pre_ in (("full", "0.01", "V128_s%d"), ("crop", "0.01", "crop_V128_s%d"), ("full", "cont", "cont_s%d"), ("crop", "cont", "crop_cont_s%d"))}

        def inter_bt(full_, crop_):
            cols_ = [[sender_probe(r_) for r_ in rs_] for rs_ in (full_, crop_, ref_bt_[("full", "cont")], ref_bt_[("crop", "cont")])]
            if any(x_ is None for col_ in cols_ for x_ in col_):
                return None
            f_, c_, cf_, cc_ = (np.array(col_) for col_ in cols_)
            return (f_ - c_) - (cf_ - cc_)

        i0_ = inter_bt(ref_bt_[("full", "0.01")], ref_bt_[("crop", "0.01")])
        for rule_, key_ in (("BT1", "births"), ("BT3", "retention"), ("BT4", "retention")):
            if stored_e2(bt, rule_, "status") not in ("SUPPORTED", "REFUTED"):
                continue
            arm_ = "lp" if key_ == "births" else "ep"
            oks_ = []
            for pol_ in ("full", "crop"):
                x_ = []
                for s_, r_ in enumerate(names_bt_[(arm_, pol_)]):
                    if key_ == "births":
                        x_.append(float(np.setdiff1d(zb_[r_ + ":final"], zb_[r_ + ":5"]).size))
                    else:
                        base_ = u_bt(ref_bt_[(pol_, "0.01")][s_], 100)
                        x_.append((u_bt(r_, 100) - base_) / (u_bt(r_, 5) - base_))
                m_, lo_, hi_ = ci_bt(x_)
                check("BT %s: mean %s, %s" % (rule_, key_, pol_), m_, stored_e2(bt, rule_, "cells", pol_, "mean"), 1e-9)
                check("BT %s: lower end of the interval, %s" % (rule_, pol_), lo_, (stored_e2(bt, rule_, "cells", pol_, "ci95") or [None])[0], 1e-6)   # 1e-6: the gate's t table has nine digits (first run: 1.0e-9)
                oks_.append({"BT1": m_ >= 20 and lo_ > 0, "BT3": m_ >= 0.75 and lo_ > 0.5, "BT4": m_ <= 0.25 and hi_ < 0.5}[rule_])
            status_bt(rule_, all(oks_))
        if stored_e2(bt, "BT2", "status") in ("SUPPORTED", "REFUTED"):
            means_ = {pol_: float(np.mean([u_bt(r_, 100) for r_ in names_bt_[("lp", pol_)]])) for pol_ in ("full", "crop")}
            for pol_ in means_:
                check("BT BT2: mean symbols used at the end, %s" % pol_, means_[pol_], stored_e2(bt, "BT2", "mean_u100", pol_), 1e-9)
            status_bt("BT2", all(m_ >= 96 for m_ in means_.values()))
        for rule_, arm_, minus_ in (("BT5", "lp", False), ("BT6", "ep", False), ("BT7", "lp", True), ("BT8", "ep", True)):
            if stored_e2(bt, rule_, "status") not in ("SUPPORTED", "REFUTED"):
                continue
            i_ = inter_bt(names_bt_[(arm_, "full")], names_bt_[(arm_, "crop")])
            d_ = None if i_ is None or (minus_ and i0_ is None) else (i0_ - i_ if minus_ else i_)
            if d_ is None:
                check("BT %s: interaction" % rule_, None, stored_e2(bt, rule_, "mean"), 1e-9)
                continue
            m_, lo_, _ = ci_bt(d_)
            check("BT %s: mean %s" % (rule_, "drop of the interaction" if minus_ else "interaction"), m_, stored_e2(bt, rule_, "mean"), 1e-9)
            check("BT %s: lower end of its interval" % rule_, lo_, (stored_e2(bt, rule_, "ci95") or [None])[0], 1e-6)
            status_bt(rule_, m_ >= 5.0 and lo_ > 0)

    # ---- block BW (when does a late usage-balance push stop working?), registered before its first run.  Independent of game/bw_gate.py: its own csv reader, symbol sets with numpy set operations.
    bw = J("runs_core/bw_verdict.json")
    if bw is not None:
        bw_codes_path_ = os.path.join(G, "runs_core", "stability", "bw_codes.npz")
        zw_ = np.load(bw_codes_path_, allow_pickle=False) if os.path.exists(bw_codes_path_) else None

        def used_bw(run_, after_):
            path_ = os.path.join(G, "runs", run_, "metrics.csv")
            if not os.path.exists(path_):
                return None
            with open(path_) as f_:
                for row_ in csv.DictReader(f_):
                    if row_.get("used") and int(row_["epoch"]) == after_ - 1:
                        return float(row_["used"])
            return None

        def ci_bw(x_):
            x_ = np.asarray(x_, float)
            h_ = student_t.ppf(0.975, len(x_) - 1) * x_.std(ddof=1) / np.sqrt(len(x_))
            return float(x_.mean()), float(x_.mean() - h_)

        def status_bw(rule_, ok_):
            got_ = stored_e2(bw, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("BW %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        runs_bw_ = {p_: ["bw_V128_full_p%d_s%d" % (p_, s_) for s_ in range(5)] for p_ in (10, 25, 50)}
        push_bw_ = {p_: [used_bw(r_, p_) for r_ in rs_] for p_, rs_ in runs_bw_.items()}
        if all(u_ is not None for x_ in push_bw_.values() for u_ in x_):
            passed_bw_ = all(u_ <= 60 for x_ in push_bw_.values() for u_ in x_)
            status_bw("BW0", passed_bw_)
            if stored_e2(bw, "BW1", "status") == "VOID":
                for rule_ in ("BW1", "BW2", "BW3", "BW4", "BW5"):
                    check("BW %s: void because BW0 failed (1 = failed)" % rule_, float(not passed_bw_), 1.0, 0)
            elif zw_ is not None:
                births_bw_ = {p_: [float(np.setdiff1d(zw_["%s:final" % r_], zw_["%s:%d" % (r_, p_)]).size) for r_ in rs_] for p_, rs_ in runs_bw_.items()}
                for rule_, p_ in (("BW1", 10), ("BW2", 25), ("BW3", 50)):
                    if stored_e2(bw, rule_, "status") in ("SUPPORTED", "REFUTED"):
                        m_, lo_ = ci_bw(births_bw_[p_])
                        check("BW %s: mean births, push at epoch %d" % (rule_, p_), m_, stored_e2(bw, rule_, "mean"), 1e-9)
                        check("BW %s: lower end of the interval" % rule_, lo_, (stored_e2(bw, rule_, "ci95") or [None])[0], 1e-6)
                        status_bw(rule_, m_ >= 20 and lo_ > 0)
                if stored_e2(bw, "BW4", "status") in ("SUPPORTED", "REFUTED"):
                    d_ = [a_ - b_ for a_, b_ in zip(births_bw_[10], births_bw_[50])]
                    m_, lo_ = ci_bw(d_)
                    check("BW BW4: mean births(10) - births(50)", m_, stored_e2(bw, "BW4", "mean"), 1e-9)
                    check("BW BW4: lower end of the interval", lo_, (stored_e2(bw, "BW4", "ci95") or [None])[0], 1e-6)
                    status_bw("BW4", m_ >= 20 and lo_ > 0)
                if stored_e2(bw, "BW5", "status") in ("SUPPORTED", "REFUTED"):
                    gaps_bw_ = {p_: max(abs(used_bw(r_, p_ + 10) - used_bw(r_, 100)) for r_ in rs_) for p_, rs_ in runs_bw_.items()}
                    for p_, g_ in gaps_bw_.items():
                        check("BW BW5: largest |u(P + 10) - u(100)|, push at epoch %d" % p_, g_, stored_e2(bw, "BW5", "largest_gap", str(p_)), 1e-9)
                    status_bw("BW5", all(g_ <= 3 for g_ in gaps_bw_.values()))

    # ---- block XU (cross-time play under filled codebooks), registered before its first run.  Independent of game/xu_gate.py and xt_gate.py: scores as candidates x messages, translation by counting pairs.
    xu = J("runs_core/xu_verdict.json")
    xu_paths_ = {"bt": os.path.join(G, "runs_core", "stability", "xu_raw.npz"), "xt": os.path.join(G, "runs_core", "stability", "xt_raw.npz")}
    if xu is not None and all(os.path.exists(p_) for p_ in xu_paths_.values()) and stored_e2(xu, "XU0", "status") in ("SUPPORTED", "REFUTED"):
        zu_ = {k_: np.load(p_, allow_pickle=False) for k_, p_ in xu_paths_.items()}
        arms_xu_ = {"EP_full": [("bt_V128_full_ep_s%d" % s_, "bt") for s_ in range(5)], "EP_crop": [("bt_V128_crop_ep_s%d" % s_, "bt") for s_ in range(5)],
                    "LP_full": [("bt_V128_full_lp_s%d" % s_, "bt") for s_ in range(5)], "LP_crop": [("bt_V128_crop_lp_s%d" % s_, "bt") for s_ in range(5)],
                    "FF": [("lg_V128_FF_s%d" % s_, "xt") for s_ in range(3)], "CC": [("lg_V128_CC_s%d" % s_, "xt") for s_ in range(3)], "B03": [("lg_V128_full_b0.3_s%d" % s_, "xt") for s_ in range(3)]}
        blocks_xu_ = {k_: [row_[i_ * 128:(i_ + 1) * 128] for row_ in zu_[k_]["perms"].astype(int) for i_ in range(len(row_) // 128)] for k_ in zu_}
        chance_xu_ = 1.0 / 128

        def listener_xu(k_, run_):
            rep_ = zu_[k_]["%s:z:final" % run_].astype(float)
            return rep_ / np.sqrt((rep_ ** 2).sum(1))[:, None], zu_[k_]["%s:E:final" % run_].astype(float)

        def share_xu(k_, words_, rep_, emb_):
            msg_ = emb_[:, words_].T
            ok_ = np.concatenate([(rep_[b_] @ msg_[b_].T).argmax(axis=0) == np.arange(128) for b_ in blocks_xu_[k_]])
            return float(ok_.sum()) / len(ok_)

        def renamed_xu(from_, to_):
            counts_ = {}
            for x_, y_ in zip(from_.tolist(), to_.tolist()):
                counts_[(x_, y_)] = counts_.get((x_, y_), 0) + 1
            table_ = {}
            for (x_, y_), n_ in sorted(counts_.items()):
                if x_ not in table_ or n_ > table_[x_][1]:
                    table_[x_] = (y_, n_)
            return np.array([table_[x_][0] for x_ in from_.tolist()])

        def code_xu(k_, run_, e_):
            return zu_[k_]["%s:codes:%s" % (run_, e_)].astype(int)

        per_xu_, pipe_xu_ = {}, 0.0
        for a_, rs_ in arms_xu_.items():
            for run_, k_ in rs_:
                rep_, emb_ = listener_xu(k_, run_)
                w_ = share_xu(k_, code_xu(k_, run_, "final"), rep_, emb_)
                if k_ == "bt":
                    pipe_xu_ = max(pipe_xu_, abs(w_ - float(zu_[k_]["%s:metrics_acc:final" % run_])))
                others_ = [o_ for o_, _ in rs_ if o_ != run_]
                floors_ = [(share_xu(k_, renamed_xu(code_xu(k_, o_, "25"), code_xu(k_, run_, "final")), rep_, emb_) - chance_xu_) / (w_ - chance_xu_) for o_ in others_]
                c25_ = code_xu(k_, run_, "25")
                per_xu_[run_] = {"k25": (share_xu(k_, c25_, rep_, emb_) - chance_xu_) / (w_ - chance_xu_), "kT25": (share_xu(k_, renamed_xu(c25_, code_xu(k_, run_, "final")), rep_, emb_) - chance_xu_) / (w_ - chance_xu_),
                                 "floor": float(np.mean(floors_))}
        check("XU XU0: largest |end game accuracy recomputed - the trainer's|", pipe_xu_, stored_e2(xu, "XU0", "largest_difference"), 1e-9)

        def status_xu(rule_, ok_):
            got_ = stored_e2(xu, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("XU %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        status_xu("XU0", pipe_xu_ <= 0.005)
        if stored_e2(xu, "XU1", "status") == "VOID":
            for rule_ in ("XU1", "XU2", "XU3", "XU4", "XU5"):
                check("XU %s: void because XU0 failed (1 = failed)" % rule_, float(pipe_xu_ > 0.005), 1.0, 0)
        else:
            arm_mean_xu_ = {a_: float(np.mean([per_xu_[r_]["k25"] for r_, _ in rs_])) for a_, rs_ in arms_xu_.items()}
            for rule_, a_, ref_, thr_ in (("XU1", "EP_full", "FF", 0.15), ("XU2", "EP_crop", "CC", 0.10), ("XU3", "LP_full", "FF", 0.15)):
                if stored_e2(xu, rule_, "status") in ("SUPPORTED", "REFUTED"):
                    d_ = arm_mean_xu_[a_] - arm_mean_xu_[ref_]
                    check("XU %s: difference of the arm means, %s minus %s" % (rule_, a_, ref_), d_, stored_e2(xu, rule_, "difference"), 1e-9)
                    status_xu(rule_, d_ >= thr_)
            if stored_e2(xu, "XU4", "status") in ("SUPPORTED", "REFUTED"):
                d_ = arm_mean_xu_["EP_full"] - arm_mean_xu_["B03"]
                check("XU XU4: difference of the arm means, EP_full minus B03", d_, stored_e2(xu, "XU4", "difference"), 1e-9)
                status_xu("XU4", abs(d_) <= 0.10)
            if stored_e2(xu, "XU5", "status") in ("SUPPORTED", "REFUTED"):
                x_ = np.array([per_xu_[r_]["kT25"] - per_xu_[r_]["floor"] for r_, _ in arms_xu_["EP_full"]])
                lo_ = x_.mean() - student_t.ppf(0.975, len(x_) - 1) * x_.std(ddof=1) / np.sqrt(len(x_))
                check("XU XU5: mean own-run minus strangers' floor, EP_full", float(x_.mean()), stored_e2(xu, "XU5", "mean"), 1e-9)
                check("XU XU5: lower end of its 95% interval", float(lo_), (stored_e2(xu, "XU5", "ci95") or [None])[0], 1e-6)
                status_xu("XU5", x_.mean() >= 0.05 and lo_ > 0)

    # ---- block BM (the probability that the Sender gives to the symbols it does not send, at the epoch of a push), registered before its export.  Independent of game/bm_gate.py: its own run list, symbol sets with
    # numpy set operations, scipy's Mann-Whitney U and Spearman, a vectorised threshold fit.
    bm = J("runs_core/bm_verdict.json")
    st_bm_ = os.path.join(G, "runs_core", "stability")
    zbm_ = {k_: (np.load(os.path.join(st_bm_, f_), allow_pickle=False) if os.path.exists(os.path.join(st_bm_, f_)) else None) for k_, f_ in (("bt", "bt_codes.npz"), ("bw", "bw_codes.npz"), ("st", "bm_stats.npz"))}
    if bm is not None and all(z_ is not None for z_ in zbm_.values()) and stored_e2(bm, "BM0", "status") in ("SUPPORTED", "REFUTED"):
        from scipy.stats import mannwhitneyu
        pop_bm_ = [("bt_V128_%s_lp_s%d" % (pol_, s_), pol_, 5, "bt") for pol_ in ("full", "crop") for s_ in range(5)]
        pop_bm_ += [("bw_V128_%s_p%d_s%d" % (pol_, p_, s_), pol_, p_, "bw") for pol_, p_, n_ in (("full", 10, 5), ("full", 25, 5), ("full", 50, 5), ("crop", 25, 3)) for s_ in range(n_)]
        info_bm_ = {}
        for run_, pol_, p_, src_ in pop_bm_:
            cp_, cf_ = zbm_[src_]["%s:%d" % (run_, p_)].astype(int), zbm_[src_]["%s:final" % run_].astype(int)
            unused_ = np.setdiff1d(np.arange(128), cp_)
            born_ = np.isin(unused_, cf_)
            s_all_ = zbm_["st"]["%s:%d:log10_pmean" % (run_, p_)].astype(float)
            cnt_ = zbm_["st"]["%s:%d:count" % (run_, p_)].astype(float)
            info_bm_[run_] = {"pol": pol_, "P": p_, "s": s_all_[unused_], "born": born_, "births": int(born_.sum()), "m": float(np.median(s_all_[unused_])),
                              "l1": float(np.abs(cnt_ - np.bincount(cp_, minlength=128)).sum()), "sd": int(np.setxor1d(np.nonzero(cnt_ > 0)[0], np.unique(cp_)).size)}
        cell_bm_ = lambda pol_, p_: [r_ for r_ in info_bm_.values() if r_["pol"] == pol_ and r_["P"] == p_]

        def status_bm(rule_, ok_):
            got_ = stored_e2(bm, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("BM %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        l1_bm_, sd_bm_ = max(r_["l1"] for r_ in info_bm_.values()), max(r_["sd"] for r_ in info_bm_.values())
        check("BM BM0: largest L1 distance between the recomputed and the stored symbol counts", l1_bm_, stored_e2(bm, "BM0", "largest_l1"), 1e-9)
        check("BM BM0: largest difference between the sets of symbols in use", float(sd_bm_), stored_e2(bm, "BM0", "largest_symbol_set_difference"), 1e-9)
        pipe_bm_ = l1_bm_ <= 20 and sd_bm_ <= 1
        status_bm("BM0", pipe_bm_)
        if stored_e2(bm, "BM1", "status") == "VOID":
            for rule_ in ("BM1", "BM2", "BM3", "BM4", "BM5"):
                check("BM %s: void because BM0 failed (1 = failed)" % rule_, float(not pipe_bm_), 1.0, 0)
        else:
            m_bm_ = {p_: [r_["m"] for r_ in cell_bm_("full", p_)] for p_ in (5, 10, 25, 50)}
            mean_bm_ = {p_: float(np.mean(x_)) for p_, x_ in m_bm_.items()}
            if stored_e2(bm, "BM1", "status") in ("SUPPORTED", "REFUTED"):
                for p_ in (5, 10, 25, 50):
                    check("BM BM1: cell mean of m, push at epoch %d" % p_, mean_bm_[p_], stored_e2(bm, "BM1", "cell_means", str(p_)), 1e-9)
                check("BM BM1: mean of m at epoch 5 minus at epoch 50", mean_bm_[5] - mean_bm_[50], stored_e2(bm, "BM1", "fall_5_to_50"), 1e-9)
                status_bm("BM1", mean_bm_[5] > mean_bm_[10] > mean_bm_[25] > mean_bm_[50] and mean_bm_[5] - mean_bm_[50] >= 2.0 and min(m_bm_[5]) > max(m_bm_[50]))
            if stored_e2(bm, "BM2", "status") in ("SUPPORTED", "REFUTED"):
                auc_bm_ = [mannwhitneyu(r_["s"][r_["born"]], r_["s"][~r_["born"]]).statistic / (r_["born"].sum() * (~r_["born"]).sum()) for r_ in cell_bm_("full", 10)]
                check("BM BM2: mean AUC of the probability for 'born', pushes at epoch 10", float(np.mean(auc_bm_)), stored_e2(bm, "BM2", "mean"), 1e-9)
                check("BM BM2: smallest AUC", float(min(auc_bm_)), stored_e2(bm, "BM2", "min"), 1e-9)
                status_bm("BM2", np.mean(auc_bm_) >= 0.85 and min(auc_bm_) >= 0.75)
            if stored_e2(bm, "BM3", "status") in ("SUPPORTED", "REFUTED"):
                c_bm_, f_bm_ = [r_["m"] for r_ in cell_bm_("crop", 25)], [r_["m"] for r_ in cell_bm_("full", 25)]
                check("BM BM3: smallest m of the crop runs at epoch 25", float(min(c_bm_)), float(min(stored_e2(bm, "BM3", "m_crop"))), 1e-9)
                check("BM BM3: largest m of the full runs at epoch 25", float(max(f_bm_)), float(max(stored_e2(bm, "BM3", "m_full"))), 1e-9)
                status_bm("BM3", min(c_bm_) > max(f_bm_))
            if stored_e2(bm, "BM4", "status") in ("SUPPORTED", "REFUTED"):
                rho_bm_ = float(spearmanr([r_["births"] for r_ in info_bm_.values()], [r_["m"] for r_ in info_bm_.values()])[0])
                check("BM BM4: Spearman correlation of births and m over the 28 runs", rho_bm_, stored_e2(bm, "BM4", "spearman"), 1e-9)
                status_bm("BM4", rho_bm_ >= 0.80)
            if stored_e2(bm, "BM5", "status") in ("SUPPORTED", "REFUTED"):
                grid_bm_ = np.arange(-300, 1) / 20.0
                runs10_ = cell_bm_("full", 10)
                err_bm_ = sum(np.abs((r_["s"][None, :] > grid_bm_[:, None]).sum(1) - r_["births"]) for r_ in runs10_)
                best_bm_ = grid_bm_[err_bm_ == err_bm_.min()]
                c_star_ = float(best_bm_[(len(best_bm_) - 1) // 2])
                check("BM BM5: the threshold fitted to the pushes at epoch 10", c_star_, stored_e2(bm, "BM5", "c_star"), 1e-12)
                diffs_bm_ = {p_: float(np.mean([(r_["s"] > c_star_).sum() for r_ in cell_bm_("full", p_)]) - np.mean([r_["births"] for r_ in cell_bm_("full", p_)])) for p_ in (5, 25, 50)}
                for p_, d_ in diffs_bm_.items():
                    check("BM BM5: predicted minus observed births, mean, push at epoch %d" % p_, d_, stored_e2(bm, "BM5", "cells", str(p_), "difference_of_means"), 1e-9)
                status_bm("BM5", all(abs(d_) <= 10.0 for d_ in diffs_bm_.values()))

    # ---- block RS (pilot: does a restart of the learning rate reopen the window at epoch 50?), registered before its first run.  Independent of game/rs_gate.py: its own file readers and set operations.
    rs = J("runs_core/rs_verdict.json")
    if rs is not None and stored_e2(rs, "RS0", "status") in ("SUPPORTED", "REFUTED"):
        def codes_rs_(run_, epoch_):
            path_ = os.path.join(G, "runs", run_, "codes_e%d.npy" % epoch_)
            return np.load(path_, allow_pickle=False).astype(int) if os.path.exists(path_) else None

        def births_rs_(a_, s_):
            p_, e_ = codes_rs_("rs_V128_full_E50_parent_s%d" % s_, 50), codes_rs_("rs_V128_full_E50_%s_s%d" % (a_, s_), 100)
            return None if p_ is None or e_ is None else float(np.setdiff1d(e_, p_).size)

        def status_rs(rule_, ok_):
            got_ = stored_e2(rs, rule_, "status")
            if got_ in ("SUPPORTED", "REFUTED"):
                check("RS %s: status re-derived (1 = supported)" % rule_, float(bool(ok_)), float(got_ == "SUPPORTED"), 0)

        b_rs_ = {(a_, s_): births_rs_(a_, s_) for a_ in ("A1", "A2", "A3", "A4") for s_ in (0, 1)}
        have_rs_ = lambda arms_: all(b_rs_[(a_, s_)] is not None for a_ in arms_ for s_ in (0, 1))
        ctrl_ = None
        if have_rs_(("A1", "A3")):
            for a_, key_ in (("A1", "births_A1"), ("A3", "births_A3")):
                for i_, s_ in enumerate((0, 1)):
                    check("RS RS0: births of %s, seed %d" % (a_, s_), b_rs_[(a_, s_)], (stored_e2(rs, "RS0", key_) or [None, None])[i_], 1e-9)
            ctrl_ = all(b_rs_[("A1", s_)] <= 3 and b_rs_[("A3", s_)] <= 3 for s_ in (0, 1))
            status_rs("RS0", ctrl_)
        if stored_e2(rs, "RS1", "status") == "VOID" and ctrl_ is not None:
            for rule_ in ("RS1", "RS2", "RS3", "RS4"):
                check("RS %s: void because RS0 failed (1 = failed)" % rule_, float(not ctrl_), 1.0, 0)
        elif ctrl_:
            if have_rs_(("A3", "A4")) and stored_e2(rs, "RS1", "status") in ("SUPPORTED", "REFUTED"):
                for i_, s_ in enumerate((0, 1)):
                    check("RS RS1: births of A4, seed %d" % s_, b_rs_[("A4", s_)], (stored_e2(rs, "RS1", "births_A4") or [None, None])[i_], 1e-9)
                status_rs("RS1", all(b_rs_[("A4", s_)] - b_rs_[("A3", s_)] >= 10 for s_ in (0, 1)))
            if have_rs_(("A2",)) and stored_e2(rs, "RS2", "status") in ("SUPPORTED", "REFUTED"):
                status_rs("RS2", all(b_rs_[("A2", s_)] <= 3 for s_ in (0, 1)))
            if have_rs_(("A4",)) and stored_e2(rs, "RS3", "status") in ("SUPPORTED", "REFUTED"):
                status_rs("RS3", all(b_rs_[("A4", s_)] >= 20 for s_ in (0, 1)))
            if stored_e2(rs, "RS4", "status") in ("SUPPORTED", "REFUTED"):
                gaps_ = [abs(sender_probe("rs_V128_full_E50_A4_s%d" % s_) - sender_probe("rs_V128_full_E50_A3_s%d" % s_)) for s_ in (0, 1)]
                for i_, g_ in enumerate(gaps_):
                    check("RS RS4: |probe(A4) - probe(A3)|, seed %d" % i_, g_, (stored_e2(rs, "RS4", "abs_probe_gap") or [None, None])[i_], 1e-9)
                status_rs("RS4", all(g_ <= 2.0 for g_ in gaps_))

    out = args.out
    if skipped and out == os.path.join(ROOT, "audit", "headline_recomputation.txt"):
        print("(audit/headline_recomputation.txt was not rewritten: %s were skipped)" % ", ".join(skipped))
    else:
        open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\n%d line(s) mismatch" % len(bad) if bad else "\nall recomputed headline numbers agree with the stored ones")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
