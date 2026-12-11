"""Compare a re-made Figure 1 (the channel-by-augmentation interaction) with the stored one, and print what it shows.

    python audit/check_key_figure.py NEW_SUMMARY.json STORED_SUMMARY.json NEW_FIGURE.png STORED_FIGURE.png

reproduce_figures.sh key recomputes core_summary.json from the per-run files (game/interaction_analysis.py), draws the figure from it, and calls this.
Three things are reported: whether the recomputed summary equals the stored one (every number, relative tolerance 1e-9), the numbers the figure plots
(the interaction in points on the raw scale, with its 95% t interval over the five paired seeds), and whether the PNG equals the stored one pixel by pixel
(the numbers are platform independent, the pixels depend on the fonts and the anti-aliasing of the machine; a small difference is not an error).
Exit status 0 if the two summaries agree, 1 if not.  Needs numpy and matplotlib.
"""
import json
import sys

import numpy as np


def compare(a, b, path="", tol=1e-9, out=None):
    """Collect (path, a, b) for every leaf that differs; floats compare with a relative tolerance."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + str(k), a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                compare(a[k], b[k], path + "/" + str(k), tol, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, "%s[%d]" % (path, i), tol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not (a == b or abs(a - b) <= tol * max(1.0, abs(a), abs(b))):
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def main():
    new_json, old_json, new_png, old_png = sys.argv[1:5]
    new, old = json.load(open(new_json)), json.load(open(old_json))
    diff = compare(new, old)
    if diff:
        print("core_summary.json: %d numbers differ from the stored file, for example %s: %r vs %r" % ((len(diff),) + diff[0]))
    else:
        print("core_summary.json, recomputed from the per-run files: every number equals the stored file")
    print("\nFigure 1 plots the interaction = drop(channel) - drop(continuous), full -> crop and flip, in points of linear-probe accuracy (raw scale):")
    print("  %-16s %8s  %-18s  per seed (0..4)" % ("channel", "mean", "95% t interval"))
    for label, v in new["interaction"].items():
        m, lo, hi, n = v["raw"]["all"]
        seeds = " ".join("%+5.1f" % x for _, x in sorted(v["per_seed"]["raw"].items(), key=lambda kv: int(kv[0])))
        print("  %-16s %+8.1f  [%+6.1f, %+6.1f]   %s   (n = %d)" % (label, m, lo, hi, seeds, n))
    try:
        from matplotlib.image import imread
        a, b = imread(new_png), imread(old_png)
        if a.shape != b.shape:
            small = abs(a.shape[0] - b.shape[0]) <= 8 and abs(a.shape[1] - b.shape[1]) <= 8
            print("\n%s: %d x %d pixels, the stored figure has %d x %d%s" % (new_png, a.shape[1], a.shape[0], b.shape[1], b.shape[0],
                  " (a rendering detail: another version of matplotlib crops the figure a pixel or two differently; the numbers above are what it plots)" if small else ""))
        else:
            d = float(np.abs(a.astype(float) - b.astype(float)).max())
            print("\n%s: %s" % (new_png, "pixel for pixel equal to the stored figure" if d == 0 else "differs from the stored figure by at most %.1f/255 in a pixel (fonts or anti-aliasing of this machine)" % (255 * d)))
    except (OSError, ValueError) as e:
        print("\nthe PNG could not be compared: %s" % e)
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
