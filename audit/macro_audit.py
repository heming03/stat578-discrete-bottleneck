"""A stricter check of report/paper/numbers_final.tex than number_index.py:  python audit/macro_audit.py

number_index.py asks whether a number occurs in ANY result file; a rounding slip can pass by coincidence.  Here each macro is looked for only in the files its own comment names, or, if that names none, in the
files last named in its section and in the section header, and only at the macro's own precision (half-up rounding of the source value; where the macro's comment says percent, 100 times the value is also tried).  A line is
reported when no source file can be found or no number there rounds to the macro.  A reported line is not necessarily wrong (derived quantities such as logarithms or sums are not in the files): it has to be
read by hand.  Exit status 0 always; the report is for reading.
"""
import glob
import json
import os
import re
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(ROOT, "report", "paper", "numbers_final.tex")
FILE_RE = re.compile(r"[A-Za-z0-9_./-]+\.(?:txt|json|md|csv)")
NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SEARCH = ("", "game", "game/runs_core", "report", "audit", "docs")
_cache = {}
_head = {}


def resolve(name):
    out = []
    for base in SEARCH:
        p = os.path.join(ROOT, base, name)
        hits = glob.glob(p)
        if hits:
            out.extend(hits)
            break
    if not out:
        m = re.match(r"(.*)_s(\d)-(\d)(/.*)", name)
        if m:
            for s in range(int(m.group(2)), int(m.group(3)) + 1):
                out.extend(resolve("%s_s%d%s" % (m.group(1), s, m.group(4))))
    extra = []
    for p in out:
        b = os.path.basename(p)
        m = re.match(r"(synth\w+|[a-z0-9]+)_(report\.txt|verdict\.json)$", b)
        if m:
            other = os.path.join(os.path.dirname(p), m.group(1) + ("_verdict.json" if m.group(2) == "report.txt" else "_report.txt"))
            if os.path.exists(other):
                extra.append(other)
        if b.endswith(".txt") and os.path.exists(p[:-4] + ".json"):
            extra.append(p[:-4] + ".json")
    return sorted(set(out + extra))


def numbers(path):
    if path not in _cache:
        vals = []
        if path.endswith(".json"):
            def walk(x):
                if isinstance(x, dict):
                    for y in x.values():
                        walk(y)
                elif isinstance(x, list):
                    for y in x:
                        walk(y)
                elif isinstance(x, (int, float)) and not isinstance(x, bool):
                    vals.append(float(x))
                elif isinstance(x, str):
                    vals.extend(float(t) for t in NUM_RE.findall(x))
            try:
                walk(json.load(open(path)))
            except ValueError:
                pass
        else:
            vals = [float(t) for t in NUM_RE.findall(open(path, errors="replace").read().replace(",", " "))]
        _cache[path] = vals
    return _cache[path]


def headlines(path):
    """the numbers of a verdict file that are not per-seed lists: means, interval ends, gaps, thresholds, cell means"""
    if path not in _head:
        vals = []

        def walk(x, key=""):
            if isinstance(x, dict):
                for k, y in x.items():
                    if k not in ("per_seed", "seeds"):
                        walk(y, k)
            elif isinstance(x, list):
                for y in x:
                    walk(y, key)
            elif isinstance(x, (int, float)) and not isinstance(x, bool):
                vals.append(float(x))
        if path.endswith("verdict.json"):
            try:
                walk(json.load(open(path)))
            except ValueError:
                pass
        _head[path] = vals
    return _head[path]


def rounds_to(y, target, places):
    if y != y or abs(y) == float("inf"):
        return False
    q = Decimal(1).scaleb(-places)
    return Decimal(repr(y)).quantize(q, rounding=ROUND_HALF_UP) == target


def main():
    header_files, sticky = [], []
    n_checked, problems, skipped, slips = 0, [], [], []
    for lineno, line in enumerate(open(TEX), 1):
        line = line.rstrip("\n")
        if line.startswith("%"):
            found = FILE_RE.findall(line)
            if line.startswith("% ----") or line.startswith("% block") or line.startswith("% CIFAR") or line.startswith("% ===") or found:
                header_files, sticky = found, []
            continue
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\s*(%.*)?$", line)
        if not m:
            continue
        name, raw, comment = m.group(1), m.group(2), m.group(3) or ""
        own = FILE_RE.findall(comment)
        if own:
            sticky = own
        val = raw.replace("{,}", "").replace("$", "").replace("{", "").replace("}", "").replace("\u2212", "-").strip()
        if not re.fullmatch(r"[-+]?\d+(\.\d+)?", val):
            skipped.append((lineno, name, raw))
            continue
        names = (own or sticky) + [f for f in header_files if f not in (own or sticky)]
        paths = sorted(set(p for f in names for p in resolve(f)))
        places = len(val.split(".")[1]) if "." in val else 0
        target = Decimal(val.lstrip("+"))
        n_checked += 1
        if not paths:
            problems.append((lineno, name, raw, "no source file found (%s)" % ", ".join(names[:3])))
            continue
        ok = False
        for p in paths:
            for y in numbers(p):
                cands = [y]
                if re.search(r"percent|%\s*$|Pct", comment[1:] + " " + name):          # percentages of shares only where the comment says so
                    cands.append(y * 100.0)
                if target >= 0 and not val.startswith("+"):
                    cands += [abs(c) for c in cands]
                if any(rounds_to(c, target, places) for c in cands):
                    ok = True
                    break
            if ok:
                break
        if not ok:
            problems.append((lineno, name, raw, "not found at this precision in %s" % ", ".join(os.path.relpath(p, ROOT) for p in paths[:4])))
        heads = [h for p in paths for h in headlines(p)]
        signed = val.startswith(("+", "-"))
        matches = lambda h: rounds_to(h if signed else abs(h), target, places) or rounds_to(h, target, places)
        if places and heads and not any(matches(h) for h in heads):
            unit = 10.0 ** -places
            near = sorted((h for h in heads if abs((h if signed else abs(h)) - float(target)) < 1.5 * unit), key=lambda h: abs(h - float(target)))
            if near:
                slips.append((lineno, name, raw, "no headline value rounds to it; closest verdict value %.6f" % near[0]))
    print("macro audit: %d numeric macros checked against their own sources; %d reported for reading; %d non-numeric skipped" % (n_checked, len(problems), len(skipped)))
    for p in problems:
        print("  line %4d  %-22s %-10s %s" % p)
    print("possible rounding slips against the verdict files' headline values: %d" % len(slips))
    for p in slips:
        print("  line %4d  %-22s %-10s %s" % p)


if __name__ == "__main__":
    main()
