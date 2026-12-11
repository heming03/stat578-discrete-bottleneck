"""Check the numbers typed on the slides and in the notes against the data they come from.

   python3 check_numbers.py        (after make_beamer_figs.py)

Our own numbers come from figs/numbers_used.json and ../../report/superseded/numbers.json (both written by scripts from results.csv).
The paper's numbers (Dessi, Kharitonov and Baroni 2021, Tables 1 to 3) are typed from the paper and cannot be checked here.
Prints one line per check; exits with 1 if any check fails.
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
U = json.load(open(os.path.join(HERE, "figs", "numbers_used.json")))
N = json.load(open(os.path.join(HERE, "..", "..", "report", "superseded", "numbers.json")))
fails = 0


def check(label, data, typed, tol=0.05):
    global fails
    ok = abs(data - typed) <= tol
    fails += not ok
    print("%-4s %-62s data %.3f   typed %s" % ("ok" if ok else "FAIL", label, data, typed))


sw = U["sweep_means"]
for v, t in (("4", 46.5), ("10", 55.0), ("32", 62.0), ("128", 67.1), ("512", 69.2), ("2048", 70.2)):
    check("sweep mean, V=%s" % v, sw[v], t)
check("untrained network", U["floor"], 43.2)
check("continuous message", U["cont"], 78.4)
check("gap closed by V=2048 (%)", U["gap_closed_2048_pct"], 77, tol=0.5)
check("game accuracy at V=128 (%) -> 18", U["game_acc_test"]["128"], 18, tol=0.5)
check("rise V=10 -> 2048, mean over seeds -> +15", st.mean(N["rise_V2048_minus_V10_per_seed"]["sender_linear"]), 15, tol=0.5)
check("rise V=4 -> 2048 -> 24 points", sw["2048"] - sw["4"], 24, tol=0.5)
check("all five seeds positive (min of the rise)", min(N["rise_V2048_minus_V10_per_seed"]["sender_linear"]), 10.3, tol=0.1)
for key, t in (("V4", (46.5, 45.6, 34.8)), ("V2048", (70.2, 69.4, 67.9))):
    for name, typed in zip(("sender_linear", "sender_mlp", "sender_knn"), t):
        check("%s %s" % (key, name), N[key][name], typed)
a = U["aug"]
for k, t in (("V = 4", -19), ("V = 128", -29), ("V = 2048", -28), ("128 bits", -20), ("continuous", -17)):
    check("crop-only minus full, %s" % k, a[k]["diff"], t, tol=0.6)
check("crop-only V=4 below untrained", a["V = 4"]["crop"], 29.3, tol=0.1)
check("crop-only V=128 below untrained", a["V = 128"]["crop"], 38.3, tol=0.1)
check("crop-only V=2048 below untrained", a["V = 2048"]["crop"], 41.8, tol=0.1)
for v, t in (("4", 3.1), ("10", 7.8), ("32", 24.6), ("128", 63.4), ("512", 88.6), ("2048", 97.0)):
    check("collision ceiling, V=%s, N=128" % v, U["ceiling"][v], t, tol=0.05)
bk = U["bits_k"]
check("32 bits (mean of 2 seeds)", bk["32"][1], 77.3, tol=0.1)
check("64 bits (mean of 2 seeds)", bk["64"][1], 78.3, tol=0.1)
check("one symbol V=65536", U["bits_bigV"][1][1], 70.5, tol=0.05)
check("V=65536: bits the Sender really uses (script: 'about twelve')", U["bits_used_V65536"], 12, tol=0.5)
check("16 bits (mean of 2 seeds)", bk["16"][1], 72.3, tol=0.05)
pr = U["bits_pairs"]
for key in ("5 bits", "7 bits", "9 bits", "11 bits"):          # slide 14: 'a word is ahead up to 11 bits'
    check("pair %s: word minus bits is positive (slide: the word is ahead)" % key, float(pr[key]["word_minus_bits"] > 0), 1.0, tol=0)
check("pair 16 bits: bits minus word is positive (slide: the bits are ahead)", float(pr["16 bits"]["word_minus_bits"] < 0), 1.0, tol=0)
check("16 bits: both seeds of the bits above both seeds of the word (script: 'both seeds agree')",
      float(min(pr["16 bits"]["per_seed_bits"]) > max(pr["16 bits"]["per_seed_word"])), 1.0, tol=0)
bal = U["bal_V65536"]                                           # script: 'when we forced it to use more, the probe did not go up'
for w, d in bal.items():
    check("balance weight %s at V=65536: probe minus the default run is not positive" % w, float(d["probe"] <= U["bal_V65536_default"] + 0.5), 1.0, tol=0)
e2 = U["e200_16bit"]                                            # backup slide 'More bits'
check("200 epochs, V=65536 (backup: 72.9)", e2["word65536"], 72.9, tol=0.06)
check("200 epochs, 16 bits (backup: 72.5)", e2["bits16"], 72.5, tol=0.06)
G = U["gradient_slide"]          # backup slide 'The gradient estimator matters too' and 'Three explanations'
for key, t in (("quantk_k3", 37.6), ("quantk_k9", 54.1), ("quantk_k128", 69.7), ("clipk_k9", 64.5), ("clipk_k128", 79.2),
               ("sigk_k3", 52.9), ("sigk_k9", 67.2), ("sigk_k128", 78.6), ("contk3_mean", 71.1), ("V4_seeds01_mean", 48.4)):
    check("backup slides: " + key, G[key], t, tol=0.06)
for key in ("quantk_k3_n", "quantk_k9_n", "quantk_k128_n", "clipk_k9_n", "clipk_k128_n", "sigk_k3_n", "sigk_k9_n", "sigk_k128_n"):
    check("backup slides: seeds behind " + key + " (heading says 'mean of two seeds')", G[key], 2, tol=0)
ns = N["nshift"]
check("N-shift: error from V", ns["mean_abs_error_same_V"], 0.8, tol=0.05)
check("N-shift: error from V/N", ns["mean_abs_error_same_VN"], 2.8, tol=0.05)
check("MLP never above linear by more than 0.2", N["hard_runs_mlp_minus_linear"]["max"], 0.2, tol=0.05)
print("runs with MLP-minus-linear:", N["hard_runs_mlp_minus_linear"]["runs"])

# ---- the paper's numbers (typed from Dessi, Kharitonov and Baroni 2021 in make_beamer_figs.py; the slides and notes must agree with them)
P, T3 = U["paper"], U["paper_table3"]
check("paper: game accuracy, ILSVRC validation", P["game_acc_val"], 81.5)
check("paper: game accuracy, 80 unseen categories", P["game_acc_ood"], 72.0)
check("paper: chance level", P["chance"], 0.8)
check("paper: symbols used on validation photos", P["symbols_used_val"], 2042, tol=0)
check("paper noise test, no augmentation, separate networks", P["noise"]["no augmentation, separate networks"], 43.4)
check("paper noise test, no augmentation, shared network", P["noise"]["no augmentation, shared network"], 84.7)
check("paper noise test, with augmentation", P["noise"]["with augmentation"], 0.8)
check("paper linear probe, ImageNet, game Sender", T3["ImageNet"][2], 59.0)
check("paper linear probe, ImageNet, SimCLR", T3["ImageNet"][1], 60.6)
check("paper linear probe, ImageNet, supervised", T3["ImageNet"][0], 76.5)
gaps = [v[1] - v[2] for v in T3.values()]
check("paper: smallest gap to SimCLR (slide: '1 to 2 points')", min(gaps), 1.0, tol=0.05)
check("paper: largest gap to SimCLR (slide: '1 to 2 points')", max(gaps), 1.7, tol=0.05)
check("paper: smallest vocabulary tried (slides: 512)", min(int(k) for k in P["vocab"]), 512, tol=0)
check("paper: accuracy with one distractor (backup: 7.3)", P["distractors"]["1"][0], 7.3)
check("paper: accuracy with 127 distractors (backup: 81.5)", P["distractors"]["127"][0], 81.5)

# ---- the numbers must also appear, as typed, in the slides (talk.tex) or the script (notes_v2.json)
TEXT = open(os.path.join(HERE, "talk.tex"), encoding="utf-8").read() + open(os.path.join(HERE, "notes_v2.json"), encoding="utf-8").read()


def appears(label, string):
    global fails
    ok = string in TEXT
    fails += not ok
    print("%-4s %-62s looks for %r in the slides or the script" % ("ok" if ok else "FAIL", label, string))


def absent(label, string):
    """Things the speaker asked us to leave out (B&B, 'agents', shared/separate networks, nMI) must not be on the slides or in the script.
    The reference slide may name the paper's own title, which contains 'agent' but not 'AI agents'."""
    global fails
    ok = string not in TEXT
    fails += not ok
    print("%-4s %-62s looks for %r NOT in the slides or the script" % ("ok" if ok else "FAIL", label, string))


appears("sweep V=4", "%.1f" % sw["4"])
appears("sweep V=2048", "%.1f" % sw["2048"])
appears("sweep V=128 (rounded)", "%.0f" % sw["128"])
appears("untrained network", "%.1f" % U["floor"])
appears("continuous message", "%.1f" % U["cont"])
appears("gap closed", "%.0f" % U["gap_closed_2048_pct"])
appears("game accuracy at V=128", "%.0f" % U["game_acc_test"]["128"])
appears("paper: 81.5", "%.1f" % P["game_acc_val"])
appears("paper: 72.0", "%.1f" % P["game_acc_ood"])
appears("paper: symbols used", "2,042")
appears("noise test without augmentation (rounded)", "about 43% accuracy on pure noise")
appears("backup 'More bits': 32 to 64 bits are enough", "32 to 64 binary message bits")
appears("slide 14: bits at 16 bits", "72.3")
appears("slide 14: word at 65,536", "70.5")
appears("backup 'More bits': 32 bits", "77.3")
appears("backup 'More bits': 64 bits", "78.3")
appears("backup 'More bits': 128 bits", "78.6")
appears("backup 'More bits': 200 epochs, word", "72.9")
appears("backup 'More bits': 200 epochs, 16 bits", "72.5")
appears("gradient slide: identity k=3", "37.6")
appears("gradient slide: clipped k=9", "64.5")
for bad in ("Bouchacourt", "AI agents", "earlier game", "shared network", "separate network", "nMI",
            "ResNet", "December", "final report", "temperature 0.1", "temperature of 0.1", "shared encoder", "different networks",
            "80 ImageNet categories", "80 categories", "eighty categories", "1,752", "straight-through, balance loss", "Format matters",
            "bits reach the continuous level",
            # fifth round (2026-11-18): the AI line names no tool; no Mini-Project; no 'no-sharing'; no jargon label on the 'our version' slide
            "Claude", "Mini-Project", "Mini Project", "no-sharing", "straight-through estimator", "hard-forward"):
    absent("must not appear: " + bad, bad)
appears("paper: 59.0", "%.1f" % T3["ImageNet"][2])
appears("paper: 60.6", "%.1f" % T3["ImageNet"][1])
appears("paper: 76.5", "%.1f" % T3["ImageNet"][0])
# ---- the page number is printed at the bottom of every page of talk.pdf (the same number as 'Slide N' in the script)
import re
import subprocess
pdf = os.path.join(HERE, "talk.pdf")
if os.path.exists(pdf):
    npages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
    missing = []
    for k in range(1, npages + 1):
        txt = subprocess.run(["pdftotext", "-f", str(k), "-l", str(k), "-layout", pdf, "-"], capture_output=True, text=True).stdout
        if not any(re.search(r"(^|\s)%d$" % k, ln.strip()) for ln in txt.splitlines()):    # the number ends a text line (it may share the line with a label)
            missing.append(k)
    fails += bool(missing)
    print("%-4s page number printed on every page (%d pages)%s" % ("FAIL" if missing else "ok", npages, "   missing on: %s" % missing if missing else ""))
print("\n%d check(s) failed" % fails if fails else "\nall checks passed")
sys.exit(1 if fails else 0)
