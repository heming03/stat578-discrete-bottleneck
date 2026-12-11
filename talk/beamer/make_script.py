"""The speaker script as a PDF: every slide (taken from talk.pdf) with its notes underneath, and a timing page first.

   python3 make_script.py        (from talk/beamer, after talk.pdf has been built)   ->  talk_script.pdf

The slides come straight from talk.pdf, so the pictures are exactly what the audience sees.  The notes come from notes_v2.json
(through notes_gen.tex).  The order of the notes is the order of the \\note commands in talk.tex.
"""
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
WPM = 150.0


def frames(tex):
    """Titles of the frames in order, and the note id that follows each one."""
    out = []
    for m in re.finditer(r"\\begin\{frame\}(\[plain\])?(?:\{((?:[^{}]|\{[^{}]*\})*)\})?", tex):
        if m.group(1) and not m.group(2):
            out.append("Title page" if not out else "Questions")
        else:
            out.append(m.group(2) or "Questions")
    ids = re.findall(r"\\note\{\\notetext\{([a-z_]+)\}\}", tex)
    assert len(ids) == len(out), (len(ids), len(out))
    return list(zip(out, ids))


def clean(title):
    t = re.sub(r"\\[a-zA-Z]+\{?", "", title).replace("}", "").replace("$", "")
    return t.replace("\\", "").strip()


def main():
    with open(os.path.join(HERE, "talk.tex"), encoding="utf-8") as f:
        tex = f.read()
    with open(os.path.join(HERE, "notes_v2.json"), encoding="utf-8") as f:
        notes = json.load(f)
    items = frames(tex)
    rows, cum = [], 0.0
    for i, (title, nid) in enumerate(items, 1):
        words = len(re.sub(r"\[[^\]]*\]", "", notes[nid]).split())
        sec = words / WPM * 60
        backup = nid.startswith("b_")
        if not backup:
            cum += sec
        rows.append((i, clean(title) if title != "Questions" else "Questions", nid, words, sec, cum if not backup else None, backup))
    last_main = max(r[0] for r in rows if not r[6])
    body = []
    body.append(r"""\documentclass[11pt,a4paper]{article}
\usepackage[a4paper,margin=14mm]{geometry}
\usepackage[T1]{fontenc}\usepackage{textcomp}\usepackage{montserrat}\usepackage{sourcesanspro}
\usepackage{graphicx,xcolor,array}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{ilblue}{HTML}{13294B}\definecolor{ilorange}{HTML}{FF5F05}\definecolor{ilstorm}{HTML}{707372}\definecolor{ilstormC}{HTML}{C6C7C6}
\newcommand{\fs}[2]{\fontsize{#1}{#2}\selectfont}
\newcommand{\montsb}{\fontfamily{Montserrat-LF}\fontseries{sb}\selectfont}
\newcommand{\sans}{\fontfamily{SourceSansPro-LF}\selectfont}
\input{notes_gen.tex}
\newcommand{\notetext}[1]{\csname notetext@#1\endcsname}
\pagestyle{empty}\setlength{\parindent}{0pt}\hyphenpenalty=10000\exhyphenpenalty=10000\raggedright
\begin{document}
""")
    body.append(r"{\montsb\color{ilblue}\fs{18}{22}Speaker script}\par\vskip 1mm{\sans\color{ilstorm}\fs{10}{13}What Does a Network Learn to See When It Can Say Only One Word? \enspace\textperiodcentered\enspace STAT 578 final project talk, November 18, 2026}\par\vskip 6mm")
    body.append(r"{\sans\fs{11}{14.5}The spoken part is %d words, about \textbf{%.1f minutes} at %d words per minute (a fast speaker needs less). Handout limit: 12 to 15 minutes plus questions. Stage directions are in grey italics. Slides after the questions slide are backups for the discussion: not spoken.\par}\vskip 4mm" % (
        sum(r[3] for r in rows if not r[6]), cum / 60, WPM))
    body.append(r"{\montsb\color{ilorange}\fs{8}{10}TIMING\par}\vskip 1mm\begingroup\sans\fs{10}{13}\renewcommand{\arraystretch}{1.2}\begin{tabular}{@{}r>{\raggedright\arraybackslash}p{6.4cm}rrr@{}}")
    body.append(r"\textbf{\#} & \textbf{slide} & \textbf{words} & \textbf{seconds} & \textbf{clock}\\\hline")
    for i, title, nid, words, sec, c, backup in rows:
        clock = "" if c is None else "%d:%02d" % (int(c // 60), int(c % 60))
        body.append(r"%d & %s%s & %d & %d & %s\\" % (i, title.replace("&", r"\&"), r" \textit{(backup)}" if backup else "", words, round(sec), clock))
    body.append(r"\end{tabular}\endgroup\par\vskip 5mm")
    pos = {r[2]: r[0] for r in rows}
    wordsof = {r[2]: r[3] for r in rows}
    # what each cut saves, from the real text: the words that are left out, at WPM words per minute, rounded to 5 s
    saves = lambda w: 5 * round(w / WPM * 60 / 5)
    cut = {"prior": saves(wordsof["prior"] - 28),      # keep only the four short labels (about 28 words)
           "gumbel": saves(wordsof["gumbel"] - 35),    # keep one sentence
           "groups": saves(wordsof["groups"] - 45),    # keep two sentences
           "setup": saves(52)}                          # the paragraph with the two reference points (about 52 words), said on the next slide instead
    body.append(r"{\montsb\color{ilorange}\fs{8}{10}IF YOU ARE RUNNING LONG\par}\vskip 1mm{\sans\fs{10.5}{13.5}Slide %d (what makes the setup unusual): read only the four labels (saves about %d s). Slide %d (Gumbel-Softmax): one sentence (saves about %d s). Slide %d (a word is a group): two sentences (saves about %d s). Slide %d (our version): skip the two reference points and say them on the next slide (saves about %d s). Never cut the two results of the paper, the SimCLR comparison, the two findings, nor the sentence on slide %d about the longer training.\par}" % (
        pos["prior"], cut["prior"], pos["gumbel"], cut["gumbel"], pos["groups"], cut["groups"], pos["setup"], cut["setup"], pos["ftwo"]))
    for i, title, nid, words, sec, c, backup in rows:
        body.append(r"\newpage")
        tag = "BACKUP" if backup else "SLIDE %d OF %d" % (i, last_main)
        body.append(r"{\montsb\color{ilorange}\fs{8}{10}%s}\hfill{\sans\color{ilstorm}\fs{8}{10}%s}\par\vskip 2mm" % (tag, title.replace("&", r"\&")))
        body.append(r"\fcolorbox{ilstormC}{white}{\includegraphics[page=%d,width=\dimexpr\textwidth-2\fboxsep-2\fboxrule\relax]{talk.pdf}}\par\vskip 5mm" % i)
        body.append(r"{\sans\fs{12.5}{16.5}\notetext{%s}\par}" % nid)
    body.append(r"\end{document}")
    with open(os.path.join(HERE, "script.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(body))
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-jobname=talk_script", "script.tex"], cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-1500:])
            raise SystemExit("pdflatex failed")
    print("talk_script.pdf written; spoken %.1f min at %d wpm" % (cum / 60, WPM))


if __name__ == "__main__":
    main()
