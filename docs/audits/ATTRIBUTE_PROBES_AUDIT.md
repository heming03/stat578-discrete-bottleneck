# Audit of the nine-attribute analysis (2026-11-21; extended protocol, Part B1)

What is audited: the nine pixel attributes of `game/attr_lib.py` (`pixel_attribute_values`), the model-free shared-bit measure (`view_shared_info.py`), the word-attribute information (`attributes.py`, `word_info`) and the frozen-backbone attribute probes (`backbone_probes.py`) that blocks B and BC and the robustness analysis use.

## 1. Definitions (read from the code)
All attributes are computed on the clean image in [0, 1], shape 3 x 32 x 32, with luma Y = 0.299 R + 0.587 G + 0.114 B.
| attribute | definition (per image) | what it is meant to track |
|---|---|---|
| mean_r, mean_g, mean_b | mean of the channel over all pixels | the colour balance |
| brightness | mean of Y | overall lightness |
| contrast | standard deviation of Y over pixels | luminance spread |
| saturation | mean over pixels of (max over channels - min over channels) | colourfulness |
| edges | mean absolute horizontal difference of Y + mean absolute vertical difference of Y | amount of local luminance change |
| top_minus_bottom | mean of Y over the top 16 rows minus the mean over the bottom 16 rows | vertical luminance layout |
| left_minus_right | mean of Y over the left 16 columns minus the right 16 columns | horizontal luminance layout |
The first six are colour-related (colour group), the last three describe layout (layout group). They are correlated pixel statistics (red, green, blue and brightness are strongly correlated), not nine independent factors.

## 2. Label construction and the entropy of the target
Each attribute is cut into **5 equal-frequency bins**. In the backbone probes the bin edges are the 20%, 40%, 60%, 80% quantiles of the 50,000 TRAINING images and the test images are cut at those edges (so the same attribute has the same meaning on both splits; the test marginal is then almost, not exactly, uniform). In the word-attribute information of `attributes.py` the 10,000 test images are cut by their own quantiles (the difference is negligible; documented in `backbone_probes.py`). In the model-free shared bits the values of the two views are pooled and cut by their pooled quantiles. With balanced bins the entropy of every target is **log2 5 = 2.32 bits**, identical for the nine attributes; a normalisation by the target entropy is therefore a common factor and leaves every rank, every Spearman correlation and every ordering unchanged (stated, not computed). The class target (10 balanced classes) has entropy log2 10 = 3.32 bits.

## 3. Probe, split, metric, and what the 'bits' are
- Probe architecture: multinomial logistic regression (one linear layer) on the standardised 512-d frozen Sender features of the clean images; weight decay chosen on 5,000 held-out training features, then fitted on the other 45,000 (`readouts.fit_linear`, the same procedure as the class probe of the whole project); evaluated on the 10,000 test images.
- Reported per target: accuracy and **bits = log2 K - CE / ln 2**, the held-out cross-entropy CE in nats of the fitted probe. Because the labels are (almost exactly) uniform, log2 K is the label entropy, and since CE >= H(Y | features) (Gibbs), this is, in expectation, a **lower bound on the mutual information** between the attribute bin and the features: the predictive 'usable information' of the linear family (Xu et al. 2020). It can be negative (a probe worse than the uniform guess) and is clipped only in the synthetic world.
- It is **not** the mutual information, and it is not comparable across probe families. Absolute bits are reported with the entropy of the target (2.32) beside them in the text; where cells are compared the change in bits is the quantity.
- Uncertainty: the stored values have no test-set interval. The finite test set (10,000) gives a standard error of the order of 0.01 to 0.02 bit for a mean log-loss with per-image standard deviation of about 1 nat; the seed-to-seed spread of the cells (0.0 to 0.1 bit) is larger and is the one used (seed means, bootstrap over seeds in `bc_robustness.py`).

## 4. The relationship between cross-entropy and the information bound, and calibration
Cross-entropy is a proper scoring rule: an over- or under-confident probe pays for it in bits. The audit question is how much. `game/probe_calibration.py` refits the same probe for four checkpoints (V = 128 and continuous, full and crop-only, seed 0) and reports, per attribute and for the class, the accuracy, the ledger bits, the expected calibration error (15 confidence bins), the Brier score, the temperature fitted on the held-out TRAINING features, and the bits after temperature scaling.
RESULT (2026-11-21, four checkpoints: V = 128 and continuous, full and crop-only, seed 0; `runs_core/<run>/probe_calibration.json`): the probes are well calibrated. Mean absolute difference between the ledger bits and the temperature-scaled bits over the nine attributes: 0.0013, 0.0010, 0.0043, 0.0011 bit (largest single attribute: 0.009 bit); mean expected calibration error 0.026, 0.021, 0.024, 0.018; class bits 1.974 to 1.976, 2.440 to 2.440, 0.838 to 0.843, 1.749 to 1.749. These gaps are one to two orders of magnitude below the seed-to-seed differences that the report quotes (0.1 bit and more), so the attribute ledger is not an artefact of probe calibration. (The temperature is fitted on held-out training features, not on the test images.)

## 5. Semantic and nuisance attributes, and class-attribute confounding
- The nine attributes are low-level and are not 'semantic'; the class is. Calling an attribute a nuisance is a statement about the augmentation (a property that the views share or do not share), not about the class labels.
- Class-attribute confounding in CIFAR-10 is real: for example, colour attributes predict some classes (the bits of the class probe from the nine attributes are not zero), which is why block BP4 asks whether classes with a characteristic colour lose less than shape-defined classes under crop-only training (it passes by 0.5 to 0.9 points: a small effect).
- A controlled comparison is only possible where the factors are independent of the class by construction: the synthetic world (block E1: shape = class, colour, position, size and background independent of it).

## 6. What the analysis can and cannot say
It can say how the information that a linear decoder extracts from the frozen backbone about nine pixel statistics changes between cells. It cannot say that the information is the useful information, that nine attributes exhaust what the views share (the backbone loses 0.46 to 0.72 bit of the top-bottom layout in every channel while the model-free change is 0.06 bit: the attributes miss layout information), or that a rank correlation over nine correlated attributes is nine replications (see `bc_robustness.py`: permutation p, leave-one-out, group means).
