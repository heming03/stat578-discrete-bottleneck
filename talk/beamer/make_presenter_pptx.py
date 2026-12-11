"""A PowerPoint / Keynote file for presenter view: each slide of talk.pdf as a full-slide picture, the speaker notes in the notes pane.

   python3 make_presenter_pptx.py        (from talk/beamer, after talk.pdf has been built)  ->  ../talk_presenter.pptx

The slides are pictures (rendered from the Beamer PDF), so the look is exactly the Beamer look and the text is not editable in
PowerPoint: change talk.tex (or notes_v2.json) and rebuild.  The backup slides are hidden and can be reached from the slide sorter.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from pptx_lite import Deck                       # noqa: E402  (the small OOXML writer of the first version of the talk)
import make_script as ms                          # noqa: E402

OUT = os.path.join(HERE, "..", "talk_presenter.pptx")


def main():
    with open(os.path.join(HERE, "talk.tex"), encoding="utf-8") as f:
        items = ms.frames(f.read())
    with open(os.path.join(HERE, "notes_v2.json"), encoding="utf-8") as f:
        notes = json.load(f)
    png_dir = os.path.join(HERE, "slides_png")
    os.makedirs(png_dir, exist_ok=True)
    for f in os.listdir(png_dir):
        os.remove(os.path.join(png_dir, f))
    subprocess.run(["pdftoppm", "-scale-to-x", "1920", "-scale-to-y", "1080", "-png", os.path.join(HERE, "talk.pdf"), os.path.join(png_dir, "s")], check=True)
    pages = sorted(os.listdir(png_dir))
    assert len(pages) == len(items), (len(pages), len(items))
    D = Deck(title="What does a network learn to see when it can say only one word?", author="Heming Liu")
    for k, ((title, nid), page) in enumerate(zip(items, pages), 1):
        text = notes[nid]
        words = len(re.sub(r"\[[^\]]*\]", "", text).split())
        head = "[backup, for questions]" if nid.startswith("b_") else "[about %d s]" % (5 * round(words / ms.WPM * 60 / 5))
        S = D.slide(bg="FFFFFF", notes=head + "\n\n" + text, hidden=nid.startswith("b_"), label=nid)
        S.image(os.path.join(png_dir, page), 0, 0, 1920, 1080, alt="Slide %d: %s" % (k, ms.clean(title)))
    D.save(OUT)
    print("wrote", os.path.normpath(OUT), "with", len(items), "slides")


if __name__ == "__main__":
    main()
