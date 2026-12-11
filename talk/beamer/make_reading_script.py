"""The speaker script as one plain-text file that can be copied and pasted (into a phone, a teleprompter app, a note, a document).

   python3 make_reading_script.py        (from talk/beamer, after talk.tex and notes_v2.json are final)   ->  ../reading_script.txt

The words come from notes_v2.json, the same file that feeds talk_script.pdf and the notes of talk_presenter.pptx, so the three never
disagree.  The slide titles and their order come from talk.tex (make_script.frames).  No hard line breaks inside a paragraph, so that
pasting does not break the lines.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_script as ms                      # noqa: E402

OUT = os.path.join(HERE, "..", "reading_script.txt")
WPM = 150.0


def spoken_words(text):
    return len(re.sub(r"\[[^\]]*\]", "", text).split())


def main():
    with open(os.path.join(HERE, "talk.tex"), encoding="utf-8") as f:
        items = ms.frames(f.read())
    with open(os.path.join(HERE, "notes_v2.json"), encoding="utf-8") as f:
        notes = json.load(f)
    main_items = [(t, n) for t, n in items if not n.startswith("b_")]
    total_words = sum(spoken_words(notes[n]) for _, n in main_items)
    bar = "=" * 72
    out = []
    out.append("READING SCRIPT")
    out.append("What Does a Network Learn to See When It Can Say Only One Word?")
    out.append("STAT 578 final project talk, November 18, 2026. Heming Liu.")
    out.append("")
    out.append("%d words, about %.0f minutes at %d words per minute (a little less if you speak fast). The handout allows 12 to 15 minutes plus questions."
               % (total_words, total_words / WPM, WPM))
    out.append("Read the text under each heading when that slide is on the screen. Pause at each empty line. "
               "Things in [square brackets] are for you to do, not to say. "
               "The slides after 'Questions' are backups: do not read them, unless someone asks about that topic.")
    clock = 0.0
    for i, (title, nid) in enumerate(items, 1):
        text = notes[nid]
        backup = nid.startswith("b_")
        sec = spoken_words(text) / WPM * 60
        start = clock
        if not backup:
            clock += sec
        if backup and not any(n.startswith("b_") for _, n in items[: i - 1]):
            out.append("")
            out.append(bar)
            out.append("BACKUP SLIDES (only if asked)")
            out.append(bar)
        name = ms.clean(title) if title not in ("Questions",) else "Questions"
        out.append("")
        if backup:
            out.append("--- BACKUP, slide %d: %s ---" % (i, name))
        else:
            out.append("--- SLIDE %d of %d: %s   (about %d s; start at %d:%02d) ---" % (i, len(main_items), name, 5 * round(sec / 5), int(start // 60), int(start % 60)))
        out.append("")
        out.append(text.strip())
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", os.path.normpath(OUT), "-", total_words, "words,", "%.1f min" % (total_words / WPM))


if __name__ == "__main__":
    main()
