"""Pure-torch helpers for attributes.py (no torchvision, so they can be tested anywhere).

Two kinds of things live here.

1. Controlled transformations of an image with a KNOWN label, used to ask "does this backbone still know that the image was
   rotated / recoloured / zoomed?".  Each task has k labels; `apply_task(task, pixels, labels)` applies the transformation
   named by each image's label.  Pixels are in [0, 1], shape (n, 3, H, W).
       rot4     rotation by 0, 90, 180, 270 degrees                      (not in the training augmentation)
       perm6    one of the 6 permutations of the R, G, B channels         (absolute colour; colour jitter is in the augmentation)
       bright3  brightness x 0.6, x 1.0, x 1.4                            (colour jitter changes brightness)
       flip2    horizontal flip or not                                    (random flip is in the augmentation)
       zoom3    centred crop of 100%, 70%, 45% of the side, resized back  (random resized crop is in the augmentation)
       quad4    a crop of 55% of the side from one of the four corners    (where in the image: crop position)
2. Statistics of a feature matrix: class-variability collapse (NC1), alignment and uniformity of two views (Wang & Isola 2020)
   and instance re-identification between two views.
"""
import math

import torch
import torch.nn.functional as F

TASKS = {"rot4": 4, "perm6": 6, "bright3": 3, "flip2": 2, "zoom3": 3, "quad4": 4}
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
BRIGHT = (0.6, 1.0, 1.4)
ZOOM = (1.0, 0.7, 0.45)
QUAD = 0.55


def balanced_labels(n, k, generator):
    """n labels in {0..k-1}, every value used n/k times (up to rounding), in random order."""
    return torch.randperm(n, generator=generator) % k


def _resize(x, size):
    return x if x.size(-1) == size else F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def _crop(x, top, left, side):
    return _resize(x[:, :, top:top + side, left:left + side], x.size(-1))


def apply_task(task, pix, labels):
    """Transform every image by the operation its label names.  pix (n, 3, H, W) in [0, 1]; labels (n,) long."""
    k = TASKS[task]
    assert pix.size(0) == labels.size(0) and int(labels.min()) >= 0 and int(labels.max()) < k
    h = pix.size(-1)
    out = pix.clone()
    for v in range(k):
        idx = (labels == v).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        x = pix[idx]
        if task == "rot4":
            y = torch.rot90(x, v, dims=(2, 3))
        elif task == "perm6":
            y = x[:, list(PERMS[v])]
        elif task == "bright3":
            y = (x * BRIGHT[v]).clamp(0.0, 1.0)
        elif task == "flip2":
            y = x.flip(3) if v == 1 else x
        elif task == "zoom3":
            side = int(round(ZOOM[v] * h))
            top = (h - side) // 2
            y = _crop(x, top, top, side)
        else:                                                   # quad4: TL, TR, BL, BR
            side = int(round(QUAD * h))
            top = 0 if v in (0, 1) else h - side
            left = 0 if v in (0, 2) else h - side
            y = _crop(x, top, left, side)
        out[idx] = y
    return out


def subsample_per_class(labels, n_per_class, classes, seed):
    """Indices of n_per_class random examples of every class (fixed by `seed`)."""
    g = torch.Generator().manual_seed(seed)
    labels = labels.cpu()
    picks = []
    for c in range(classes):
        idx = (labels == c).nonzero(as_tuple=True)[0]
        picks.append(idx[torch.randperm(idx.numel(), generator=g)[:n_per_class]])
    return torch.cat(picks)


def nc1(feats, labels, classes):
    """Class-variability collapse of Papyan, Han & Donoho (2020): tr(S_W S_B^+) / C.  0 = every class is a point; a larger value
    means the within-class scatter is large against the between-class scatter (features are not class-collapsed)."""
    f = feats.double()
    mu = f.mean(0)
    n, d = f.shape
    s_w = torch.zeros(d, d, dtype=f.dtype, device=f.device)
    s_b = torch.zeros(d, d, dtype=f.dtype, device=f.device)
    for c in range(classes):
        fc = f[labels == c]
        if fc.size(0) == 0:
            continue
        mc = fc.mean(0)
        s_w += (fc - mc).T @ (fc - mc)
        s_b += fc.size(0) * torch.outer(mc - mu, mc - mu)
    s_w, s_b = s_w / n, s_b / n
    return (torch.trace(s_w @ torch.linalg.pinv(s_b, hermitian=True, rtol=1e-6)) / classes).item()


def center_normalise(*mats):
    """Subtract the mean of all the rows of all the matrices, then L2-normalise every row."""
    mu = torch.cat(mats, 0).mean(0, keepdim=True)
    return [F.normalize(m - mu, dim=1) for m in mats]


def alignment_uniformity(fa, fb, t=2.0):
    """Wang & Isola (2020) on centred, L2-normalised features of two views of the same images.
    alignment = mean ||a_i - b_i||^2 (smaller is better); uniformity = log mean_{i != j} exp(-t ||a_i - a_j||^2) (smaller is better)."""
    a, b = center_normalise(fa.float(), fb.float())
    align = (a - b).pow(2).sum(1).mean().item()
    d2 = torch.cdist(a, a).pow(2)
    n = a.size(0)
    off = ~torch.eye(n, dtype=torch.bool, device=a.device)
    uniform = torch.log(torch.exp(-t * d2[off]).mean()).item()
    return align, uniform


TIE_TOL = 1e-6


def reid(fa, fb, ks=(1, 5), strict=False):
    """Backbone instance re-identification (a property of the FEATURES, not of any message): for every row i of fa, is row i of fb among the k most
    cosine-similar rows of fb (after centring on the joint mean and L2 normalisation)?  The gallery is all rows of fb.

    Ties: candidates whose similarity is within TIE_TOL of the true partner's are tied with it, and the partner's rank is uniform among the tied places, so the
    score of a query is the probability that the partner lands in the top k under random tie-breaking.  Without this rule a CONSTANT representation (every
    centred feature is the zero vector, every similarity 0) would score 1.0, because no candidate is strictly ahead.  strict=True gives the old rule (ties
    count in favour of the partner); it is kept only so that the audit can show that no stored result depended on it."""
    a, b = center_normalise(fa.float(), fb.float())
    sim = a @ b.T
    d = sim.diag().unsqueeze(1)
    ahead = (sim > d + TIE_TOL).sum(1).float()              # candidates clearly more similar than the true partner
    if strict:
        ahead = (sim > d).sum(1).float()
        return {k: (ahead < k).float().mean().item() for k in ks}
    tied = ((sim - d).abs() <= TIE_TOL).sum(1).float()      # the partner itself and the candidates tied with it (>= 1)
    return {k: ((k - ahead).clamp(min=0.0) / tied).clamp(max=1.0).mean().item() for k in ks}


# ----------------------------------------------------------------------------------------------------------------------
# Corruptions (a probe fitted on clean features is evaluated on shifted test images), pixel attributes, and word statistics
# ----------------------------------------------------------------------------------------------------------------------
CORRUPTIONS = ("gray", "noise", "blur", "bright_up", "bright_down", "contrast", "perm", "pixelate")


def luma(pix):
    return 0.299 * pix[:, 0] + 0.587 * pix[:, 1] + 0.114 * pix[:, 2]


def corrupt(name, pix, seed=0):
    """A fixed, label-preserving distribution shift of images in [0, 1], (n, 3, H, W)."""
    if name == "gray":
        return luma(pix).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
    if name == "noise":
        g = torch.Generator().manual_seed(seed)
        return (pix + 0.1 * torch.randn(pix.shape, generator=g)).clamp(0.0, 1.0)
    if name == "blur":
        return F.avg_pool2d(F.avg_pool2d(pix, 3, 1, 1, count_include_pad=False), 3, 1, 1, count_include_pad=False)
    if name == "bright_up":
        return (pix * 1.4).clamp(0.0, 1.0)
    if name == "bright_down":
        return pix * 0.6
    if name == "contrast":
        m = pix.mean(dim=(1, 2, 3), keepdim=True)
        return ((pix - m) * 0.5 + m).clamp(0.0, 1.0)
    if name == "perm":
        return pix[:, [1, 2, 0]]
    if name == "pixelate":
        h = pix.size(-1)
        return F.interpolate(F.avg_pool2d(pix, 2), size=(h, h), mode="nearest")
    raise KeyError(name)


def quantile_bins(v, bins):
    """Equal-frequency bins 0..bins-1 of a 1-d tensor (ties broken by order)."""
    ranks = v.argsort().argsort()
    return (ranks * bins // v.numel()).clamp(max=bins - 1)


def pixel_attribute_values(pix):
    """Nine low-level attributes of images in [0, 1], (n, 3, H, W) -> name -> raw value per image (n,)."""
    y = luma(pix)
    h = y.size(1)
    return {
        "mean_r": pix[:, 0].mean(dim=(1, 2)), "mean_g": pix[:, 1].mean(dim=(1, 2)), "mean_b": pix[:, 2].mean(dim=(1, 2)),
        "brightness": y.mean(dim=(1, 2)), "contrast": y.std(dim=(1, 2)),
        "saturation": (pix.max(1).values - pix.min(1).values).mean(dim=(1, 2)),
        "edges": (y[:, :, 1:] - y[:, :, :-1]).abs().mean(dim=(1, 2)) + (y[:, 1:] - y[:, :-1]).abs().mean(dim=(1, 2)),
        "top_minus_bottom": y[:, : h // 2].mean(dim=(1, 2)) - y[:, h // 2:].mean(dim=(1, 2)),
        "left_minus_right": y[:, :, : h // 2].mean(dim=(1, 2)) - y[:, :, h // 2:].mean(dim=(1, 2)),
    }


def pixel_attributes(pix, bins=5):
    """The nine attributes of `pixel_attribute_values`, each cut into `bins` equal-frequency bins: name -> (labels, bins)."""
    return {k: (quantile_bins(v, bins), bins) for k, v in pixel_attribute_values(pix).items()}


def shared_attribute_info(v1, v2, bins=5, n_perm=5, seed=0):
    """Model-free information that one attribute shares across two augmented views of the same images, in bits.
    v1, v2 are the raw attribute values of view 1 and view 2 of the same n images; both are cut into the same `bins`
    equal-frequency bins (pooled over the two views) and the excess plug-in mutual information (minus a shuffled baseline)
    is returned together with the largest possible value, log2(bins)."""
    lab = quantile_bins(torch.cat([v1, v2]), bins)
    n = v1.numel()
    return excess_mi_bits(lab[:n], lab[n:], bins, bins, n_perm=n_perm, seed=seed), math.log2(bins)


# ----------------------------------------------------------------------------------------------------------------------
# InfoNCE lower bound in bits
# ----------------------------------------------------------------------------------------------------------------------
def infonce_bits(scores, target):
    """Per-query InfoNCE lower bound in BITS, log2 N - CE / ln 2, for scores (n, N) (row i = query i against its N candidates) and
    target (n,) the index of each query's positive.  For the critic that produced the scores this is a lower bound on the mutual
    information between the message and the candidate view (van den Oord et al. 2018), valid when the candidates are i.i.d. draws
    of the view marginal.  It is NOT the mutual information: it depends on the critic, can be negative, and cannot exceed log2 N."""
    return (math.log(scores.size(1)) - F.cross_entropy(scores, target, reduction="none")) / math.log(2)


def group_scores(scores, idx):
    """Sub-matrices of a full (n, n) score matrix: idx (G, m) holds G disjoint groups of m images.  Row (g, i) of the result is the
    message of image idx[g, i] against the m candidates idx[g, :]; its positive is column i (target = arange(m).repeat(G))."""
    return scores[idx.unsqueeze(2), idx.unsqueeze(1)].reshape(-1, idx.size(1))


def bootstrap_mean_ci(x, n_boot=200, seed=0, alpha=0.05):
    """Mean and percentile bootstrap interval over the rows of a 1-d tensor."""
    x = x.detach().cpu().double()
    g = torch.Generator().manual_seed(seed)
    means = x[torch.randint(0, x.numel(), (n_boot, x.numel()), generator=g)].mean(1)
    return float(x.mean()), float(means.quantile(alpha / 2)), float(means.quantile(1 - alpha / 2))
def mi_bits(a, b, na, nb):
    """Plug-in mutual information in bits between two integer variables (a in [0, na), b in [0, nb))."""
    joint = torch.bincount(a * nb + b, minlength=na * nb).view(na, nb).double()
    joint = joint / joint.sum()
    pa, pb = joint.sum(1, keepdim=True), joint.sum(0, keepdim=True)
    nz = joint > 0
    return float((joint[nz] * torch.log2(joint[nz] / (pa @ pb)[nz])).sum())


def excess_mi_bits(word, attr, n_word, n_attr, n_perm=5, seed=0):
    """MI between a word and an attribute minus the mean MI after shuffling the attribute: removes the upward bias of the plug-in
    estimate when the word has many values."""
    g = torch.Generator().manual_seed(seed)
    base = mi_bits(word, attr, n_word, n_attr)
    null = [mi_bits(word, attr[torch.randperm(attr.numel(), generator=g)], n_word, n_attr) for _ in range(n_perm)]
    return base - sum(null) / len(null)


def kappa(w1, w2, n_values):
    """Cohen's kappa between two labelings of the same items: agreement beyond what the two marginals give by chance."""
    p1 = torch.bincount(w1, minlength=n_values).double() / w1.numel()
    p2 = torch.bincount(w2, minlength=n_values).double() / w2.numel()
    p_o = float((w1 == w2).double().mean())
    p_e = float((p1 * p2).sum())
    return (p_o - p_e) / max(1.0 - p_e, 1e-12), p_o


def ari(a, b, na, nb):
    """Adjusted Rand index between two partitions given as integer labelings (invariant to relabelling the words)."""
    n = a.numel()
    cont = torch.bincount(a * nb + b, minlength=na * nb).double()
    c2 = lambda x: x * (x - 1) / 2
    sum_cells = float(c2(cont).sum())
    sum_a = float(c2(torch.bincount(a, minlength=na).double()).sum())
    sum_b = float(c2(torch.bincount(b, minlength=nb).double()).sum())
    expected = sum_a * sum_b / c2(torch.tensor(float(n))).item()
    maximum = 0.5 * (sum_a + sum_b)
    return (sum_cells - expected) / max(maximum - expected, 1e-12)


def linear_cka(x, y):
    """Linear CKA (Kornblith et al. 2019) between two feature matrices of the same n images."""
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    return float((y.T @ x).pow(2).sum() / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))
