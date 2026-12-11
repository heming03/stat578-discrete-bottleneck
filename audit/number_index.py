"""An index of every number in the project's result summaries, and a checker that asks of each number in a text where it comes from.   (A review aid for the revision stage: it flags numbers that no file can
explain; it does not decide that a matched number is right.)

    python audit/number_index.py build                         -> audit/number_index.json   (from the repository root)
    python audit/number_index.py find 12.8 [--digits 1]        -> the entries that print as 12.8 (value rounded to the digits given; percent and fraction forms too)
    python audit/number_index.py check report/report.tex       -> the numbers of the text that NO entry can explain, with their context, and the counts

Sources: every top-level game/runs_core/*.json (every numeric leaf, with its path) and game/runs_core/*.txt (every numeric token, with its line), report/superseded/numbers.json, COMPUTE_LEDGER.csv,
audit/*.txt, audit/rule_ledger.csv, EXPERIMENT_REGISTRY.csv.  NOT indexed: per-run files (runs/*, runs_synth/*, runs_core/<run>/*: the verdicts quote the numbers that matter from them) and
runs_core/inventory_server.json (it holds identifiers of the compute server).
A number in a text 'is explained' by an entry when the entry's value, rounded to the number of decimals that the text prints, equals the text's number; percent (x100) and per-cent (/100) forms count.
Numbers that are not data are skipped: years, arXiv ids, citation keys, labels, references, file names, section and equation numbers, integers up to 10, and digits glued to letters (V128, ResNet-18).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SKIP_FILES = {"inventory_server.json"}
NUM = re.compile(r"(?<![\w.])(?<![A-Za-z][-\u2212])[-+\u2212]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w])")


def parse(tok):
    t = tok.replace("\u2212", "-")
    d = len(t.split(".")[1].split("e")[0].split("E")[0]) if "." in t else 0
    try:
        return float(t), d
    except ValueError:
        return None, 0


def harvest_json(obj, src, path, out):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return
        out.append({"v": float(obj), "src": "%s::%s" % (src, path)})
    elif isinstance(obj, dict):
        for k, v in obj.items():
            harvest_json(v, src, "%s.%s" % (path, k) if path else str(k), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            harvest_json(v, src, "%s[%d]" % (path, i), out)


def harvest_text(text, src, out):
    for ln, line in enumerate(text.split("\n"), 1):
        for m in NUM.finditer(line):
            v, d = parse(m.group(0))
            if v is not None:
                out.append({"v": v, "d": d, "src": "%s:%d" % (src, ln)})


def build(root=ROOT):
    out = []
    core = os.path.join(root, "game", "runs_core")
    for p in sorted(glob.glob(os.path.join(core, "*.json"))):
        if os.path.basename(p) in SKIP_FILES:
            continue
        try:
            harvest_json(json.load(open(p)), os.path.relpath(p, root), "", out)
        except (OSError, ValueError):
            pass
    for p in sorted(glob.glob(os.path.join(core, "*.txt")) + glob.glob(os.path.join(root, "audit", "*.txt"))):
        harvest_text(open(p, errors="replace").read(), os.path.relpath(p, root), out)
    for p in (os.path.join(root, "report", "superseded", "numbers.json"),):
        if os.path.exists(p):
            harvest_json(json.load(open(p)), os.path.relpath(p, root), "", out)
    for p in (os.path.join(root, "COMPUTE_LEDGER.csv"), os.path.join(root, "audit", "rule_ledger.csv"), os.path.join(root, "EXPERIMENT_REGISTRY.csv")):
        if os.path.exists(p):
            harvest_text(open(p, errors="replace").read(), os.path.relpath(p, root), out)
    return out


def rounds_to(v, t, d):
    """True when v, rounded to d decimals (either way of rounding the half), equals t."""
    return abs(v - t) <= 0.5 * 10 ** (-d) + 1e-9


def explain(t, d, index):
    hits = []
    for e in index:
        v = e["v"]
        for form, w in (("", v), (" (x100)", 100.0 * v), (" (/100)", v / 100.0)):
            if rounds_to(w, t, d) or rounds_to(w, -t, d):
                hits.append((e["src"] + form, v))
                break
    return hits


def strip_non_data(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)                                           # comments
    tex = re.sub(r"\\(?:cite[a-z]*|ref|eqref|label|input|include|includegraphics|url|href|bibitem|bibliography|bibliographystyle|usepackage|documentclass|section|subsection|subsubsection|paragraph|begin|end)\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", tex)
    tex = re.sub(r"arXiv[: ]*\d{4}\.\d{4,5}(?:v\d+)?", " ", tex)
    tex = re.sub(r"\b\d{4}\.\d{4,5}\b", " ", tex)                                    # arXiv ids
    return tex


def check_text(tex, index, min_int=11):
    flagged, explained, skipped = [], 0, 0
    body = strip_non_data(tex)
    for m in NUM.finditer(body):
        tok = m.group(0)
        t, d = parse(tok)
        if t is None:
            continue
        if d == 0 and abs(t) < min_int:
            skipped += 1
            continue
        if d == 0 and 1900 <= abs(t) <= 2100:
            skipped += 1
            continue
        ctx = body[max(0, m.start() - 45): m.end() + 45].replace("\n", " ")
        if explain(t, d, index):
            explained += 1
        else:
            flagged.append((tok, ctx))
    return flagged, explained, skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    f = sub.add_parser("find")
    f.add_argument("number")
    f.add_argument("--digits", type=int, default=None)
    c = sub.add_parser("check")
    c.add_argument("file")
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args(argv)
    path = os.path.join(args.root, "audit", "number_index.json")
    if args.cmd == "build":
        idx = build(args.root)
        json.dump(idx, open(path, "w"))
        print("indexed %d numbers from %d sources -> %s" % (len(idx), len({e["src"].split("::")[0].split(":")[0] for e in idx}), os.path.relpath(path, args.root)))
        return 0
    idx = json.load(open(path)) if os.path.exists(path) else build(args.root)
    if args.cmd == "find":
        t, d = parse(args.number)
        d = args.digits if args.digits is not None else d
        hits = explain(t, d, idx)
        for src, v in hits[:60]:
            print("%-90s %s" % (src, v))
        print("%d entries" % len(hits))
        return 0
    tex = open(args.file, errors="replace").read()
    flagged, explained, skipped = check_text(tex, idx)
    for tok, ctx in flagged:
        print("UNEXPLAINED %-10s ...%s..." % (tok, ctx))
    print("\n%d numbers explained by an entry, %d unexplained (listed above), %d skipped as not data" % (explained, len(flagged), skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
