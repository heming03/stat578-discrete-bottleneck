# What survives a discrete bottleneck?

Information selection and augmentation in contrastive self-supervised learning. STAT 578 final project (individual), Heming Liu.

![Figure 1 of the report](report/figs_core/fig_interaction.png)

*Figure 1 of the report. When full augmentation is replaced by crop-and-flip, the Sender's frozen linear probe loses more accuracy for a narrow message channel (one word of V symbols, or k bits) than for a continuous message. The bars show that extra loss, the interaction, in points on three scales: means over five paired seeds, whiskers 95% t intervals, dots single seeds.*

Two CIFAR-10 ResNet-18s play a referential game. The Sender describes an image to the Receiver through a narrow channel, and the Receiver picks that image among N = 128 candidates. The channel is one word from a vocabulary of V symbols, a code of k bits, or a continuous vector as the control. The project asks what the Sender's backbone keeps when the channel is narrow, and how the augmentation decides it. It extends Dessì, Kharitonov and Baroni (NeurIPS 2021) with a finite-alphabet theory, a synthetic world with known factors, and experiment blocks whose decision rules were written down before the first run. Three quantities are kept apart throughout: the information the two augmented views share (model-free), the information the message communicates, and the information retained in the backbone (linear-probe bits).

**Report:** [`report/paper/main.pdf`](report/paper/main.pdf) (13 pages) · [`report/paper/supplement.pdf`](report/paper/supplement.pdf) (33 pages: the report with the complete experimental appendix) · [course handout](course/STAT578_Final_Project_Requirements.pdf)

## Reproduce a key figure with one command

```bash
pip install -r requirements.txt      # numpy, scipy, matplotlib
bash reproduce_figures.sh key        # Figure 1 of the report; about 2 seconds on one CPU thread, no GPU, no download
```

`make figure` does the same. The command recomputes `game/runs_core/core_summary.json` from the per-run files (`game/runs/*/readouts.json` and the other saved results), draws Figure 1 from it into `reproduced/`, and checks that the recomputed summary equals the stored one number for number. It then compares the picture with the one in the report (the pixels are the same on the machine that made it; another version of matplotlib or another set of fonts can change them slightly). It ends with the numbers that the figure plots, the interaction on the raw scale in points of linear-probe accuracy:

```
  channel              mean  95% t interval      per seed (0..4)
  one-hot V=4          -1.2  [  -5.7,   +3.3]    +3.3  +0.1  -1.3  -6.7  -1.2   (n = 5)
  one-hot V=128       +12.3  [ +11.1,  +13.5]   +11.6 +11.4 +13.7 +12.9 +11.8   (n = 5)
  one-hot V=2048      +11.4  [  +9.9,  +13.0]   +10.4 +10.8 +11.3 +11.0 +13.6   (n = 5)
  7 bits               +5.3  [  +4.3,   +6.3]    +6.3  +5.9  +4.2  +5.0  +5.0   (n = 5)
  128 bits             +2.7  [  +2.4,   +2.9]    +3.0  +2.5  +2.6  +2.5  +2.7   (n = 5)
```

The rest of the repository can be checked the same way, all on a CPU from the saved results:

```bash
bash reproduce_figures.sh     # all 44 figures of the report and its supplement, about 40 seconds, into report/figs_core/  (make figures)
make audit                    # about a minute: the headline numbers recomputed from the raw per-run files without the experiment code, the audit tables of the report, the theory checks, the hash pins (one block of the recomputation needs torch and is skipped without it)
make test                     # about 5 minutes: the unit tests and the tests of every gate (those that need torch or the Mini-Project 1 code are skipped if it is absent)
make paper                    # rebuild the report and the supplement (needs latexmk)
```

The scripts need Python 3 with numpy, scipy and matplotlib (checked with Python 3.13, numpy 2.1, scipy 1.15, matplotlib 3.10). Sixteen of the figure scripts (the synthetic worlds, the theory figure and a few more) also import torch; without it they are skipped with a note (`pip install -r requirements-full.txt`).

## What is where

| | |
|---|---|
| [`report/`](report/) | the report and the supplement (PDF and LaTeX source), the figures, the pre-registration and outcome of every block; [`report/README.md`](report/README.md) says which script makes each table, figure and number |
| [`game/`](game/) | all code and the saved results: the game, the probes, the synthetic world, the theory, the gates that apply the registered rules, the figure scripts and their tests ([`game/README.md`](game/README.md)) |
| [`audit/`](audit/) | independent recomputations of the headline numbers, checks of the numbers in the text, hash pins, and the ledgers ([`audit/README.md`](audit/README.md)) |
| [`experiments/same_symbol_pairs/`](experiments/same_symbol_pairs/) | block SSP (Section 4, Table 2): protocol, scripts and results |
| [`EXPERIMENT_REGISTRY.csv`](EXPERIMENT_REGISTRY.csv), [`COMPUTE_LEDGER.csv`](COMPUTE_LEDGER.csv) | every block (question, date of registration, decision rules, runs, seeds, hours, verdict), and the compute accounting by block: 1,866 runs, 305 process-hours, 271 hours of GPU device time |
| [`docs/`](docs/) | the research record: conclusions, theory, statistics, audits ([`docs/README.md`](docs/README.md)) |
| [`talk/`](talk/), [`course/`](course/) | the slides of the in-class talk; the handout and the proposal |

Every confirmatory block was written down (question, design, rules, and what each outcome changes in the report) before its first run, and a script (a "gate") applied its rules mechanically; each gate was first tested on fabricated worlds. Failed predictions are reported as failures, and the exploratory analyses are labelled as such.

## Retraining

Retraining needs one GPU, torch and torchvision, and four small modules of Mini-Project 1 (see below); the figures, the audits and the gate tests need none of them. Commands, job lists and run names are in [`docs/RETRAINING.md`](docs/RETRAINING.md). A CIFAR-10 run is 100 epochs, about half an hour on one A40.

## Reused code, data and assistance

- The ResNet-18 encoder, the CIFAR-10 pipeline with its augmentations, and the metric code come from Mini-Project 1, a team project of this course built on the course starter code (`models.py`, `data.py`, `device.py`, `metrics.py`). They are not in this repository: put the Mini-Project 1 folder next to it as `miniproject1`, or set `MP1_DIR`. `game/game.py` says so and stops if it is missing.
- The game follows Dessì, Kharitonov and Baroni (2021); the code released with their paper was read and not used. CIFAR-10 is read through the Mini-Project 1 pipeline; CIFAR-100 is downloaded only when `ALLOW_DOWNLOAD=1` is set.
- Everything else was written for this project: the game and its channels, the synthetic world, the gates, the audits and the figure scripts. The assistance I used is acknowledged in the report, in the section "Acknowledgment of AI assistance".

All training ran on one NVIDIA A40 of a shared four-GPU server that other people also used; the details and the software versions are in [`docs/RETRAINING.md`](docs/RETRAINING.md). The server's name, accounts and paths are not given in any file of the repository.
