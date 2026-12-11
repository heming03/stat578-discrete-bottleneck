# talk/: the in-class talk

The talk of 2026-11-18, "What Does a Network Learn to See When It Can Say Only One Word?". The report is the final account; the talk shows the project as it stood then.

| file | what |
|---|---|
| [`talk_slides.pdf`](talk_slides.pdf) | the slides |
| [`talk_script.pdf`](talk_script.pdf) | each slide with its speaker notes |
| [`reading_script.txt`](reading_script.txt) | the spoken words only, as plain text |
| [`QA.md`](QA.md) | notes for the questions after the talk |
| `beamer/` | the LaTeX source and the scripts that draw the slides' charts and build every file above: `bash beamer/build.sh` (TeX Live with beamer, Python with matplotlib and Pillow, `pdftoppm`) |
| `pptx_lite.py`, `script_versions/` | a small PowerPoint writer used for the presenter file, and earlier versions of the script |

The slides use ImageNet validation photos from a public sample set and CIFAR-10 pictures; the photos are not in the repository (`beamer/.gitignore`), so the pictures are drawn again only if those folders exist.
