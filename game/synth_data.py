"""A synthetic factorised image world with known ground truth (block E, report/MECHANISM_EXPERIMENTS.md).

Five independent, uniformly distributed, discrete latent factors generate a 32 x 32 RGB image:

    shape   6   circle, square, triangle, plus, ring, diamond        (the class: the 'semantic' factor)
    colour  8   hue of the object (8 equally spaced hues)
    pos     9   centre of the object on a 3 x 3 grid
    scale   3   radius of the object
    bg      4   neutral background: dark, light, vertical gradient, checker

6 x 8 x 9 x 3 x 4 = 5,184 distinct latent states.  Everything is rendered on the device from the integer factors (no data loader): a batch of 128 images costs about a millisecond.

Two views of one latent state are built the way two augmentations of one photograph are: every view INDEPENDENTLY replaces factor j by a uniformly drawn value with probability eps_j
(eps_j = 0: the factor is copied into both views, 'shared'; eps_j = 1: each view draws its own value, 'unshared'), then adds a small random translation of the object (+- 0.04 of the
half-width) and Gaussian pixel noise.  The cross-view information of factor j, I(f1_j; f2_j), is known exactly (cross_view_information) and is the quantity that the theory
(synth_theory.py) and the experiment (train_synth.py, synth_eval.py) are both written in.
"""
import math

import torch

FACTORS = ("shape", "colour", "pos", "scale", "bg")
SIZES = {"shape": 6, "colour": 8, "pos": 9, "scale": 3, "bg": 4}
SIZE_LIST = [SIZES[f] for f in FACTORS]
N_STATES = 1
for _k in SIZE_LIST:
    N_STATES *= _k
IMG = 32
JITTER = 0.04
PIXEL_NOISE = 0.03
SHAPE_NAMES = ("circle", "square", "triangle", "plus", "ring", "diamond")


# ----------------------------------------------------------------------------------------------------------------------------------------------
# latent states
# ----------------------------------------------------------------------------------------------------------------------------------------------
def state_to_factors(idx):
    """(B,) integer state index -> (B, 5) factor values (mixed radix, the first factor varies slowest)."""
    out = []
    for k in reversed(SIZE_LIST):
        out.append(idx % k)
        idx = idx // k
    return torch.stack(out[::-1], dim=1)


def factors_to_state(f):
    idx = torch.zeros(f.size(0), dtype=torch.long, device=f.device)
    for j, k in enumerate(SIZE_LIST):
        idx = idx * k + f[:, j]
    return idx


def sample_states(n, device, generator=None, distinct=True):
    """n latent states: distinct ones (a candidate set without duplicate images) or i.i.d. draws."""
    if distinct:
        assert n <= N_STATES
        return torch.randperm(N_STATES, device=device, generator=generator)[:n]
    return torch.randint(0, N_STATES, (n,), device=device, generator=generator)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# views
# ----------------------------------------------------------------------------------------------------------------------------------------------
def eps_vector(eps):
    """dict or sequence -> a list of 5 floats in [0, 1], in FACTORS order (missing keys: 0)."""
    if isinstance(eps, dict):
        v = [float(eps.get(f, 0.0)) for f in FACTORS]
    else:
        v = [float(e) for e in eps]
    assert len(v) == len(FACTORS) and all(0.0 <= e <= 1.0 for e in v)
    return v


def noisy_copy(f, eps, generator=None):
    """One view's factors: each factor replaced by a uniform draw with probability eps_j (independently per view)."""
    e = torch.tensor(eps_vector(eps), device=f.device)
    redraw = torch.rand(f.shape, device=f.device, generator=generator) < e
    new = torch.stack([torch.randint(0, k, (f.size(0),), device=f.device, generator=generator) for k in SIZE_LIST], dim=1)
    return torch.where(redraw, new, f)


def channel_matrix(k, eps):
    """T[a, f] = P(view value a | latent value f): keep with probability 1 - eps, otherwise a uniform draw."""
    t = torch.full((k, k), eps / k, dtype=torch.float64)
    t += (1 - eps) * torch.eye(k, dtype=torch.float64)
    return t


def cross_view_information(eps):
    """Exact I(f1_j; f2_j) in bits for every factor, two views that independently pass the latent value through channel_matrix; also H(f_j) = log2 K_j."""
    out = {}
    for f, e in zip(FACTORS, eps_vector(eps)):
        k = SIZES[f]
        t = channel_matrix(k, e)
        joint = t @ t.T / k                      # P(a, b) = sum_f P(f) T[a, f] T[b, f]
        pa = joint.sum(1, keepdim=True)
        pb = joint.sum(0, keepdim=True)
        nz = joint > 0
        out[f] = float((joint[nz] * torch.log2(joint[nz] / (pa @ pb)[nz])).sum())
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------------------------------------------------------
_GRID = {}


def _grid(device):
    if device not in _GRID:
        c = (torch.arange(IMG, device=device, dtype=torch.float32) + 0.5) / IMG * 2 - 1       # pixel centres in [-1, 1]
        ys, xs = torch.meshgrid(c, c, indexing="ij")
        _GRID[device] = (xs, ys)
    return _GRID[device]


def _hsv_to_rgb(h, s, v):
    """h in [0, 1); returns (..., 3)."""
    def f(n):
        k = (n + h * 6) % 6
        return v - v * s * torch.clamp(torch.minimum(torch.minimum(k, 4 - k), torch.ones_like(k)), min=0)
    return torch.stack([f(5.0), f(3.0), f(1.0)], dim=-1)


def _sdf(shape, dx, dy, r):
    """Signed distance (negative inside) of each of the six shapes, selected per image by `shape`; dx, dy: (B, H, W); r: (B, 1, 1)."""
    ax, ay = dx.abs(), dy.abs()
    circle = torch.sqrt(dx * dx + dy * dy + 1e-12) - r
    square = torch.maximum(ax, ay) - 0.82 * r
    b = 0.95 * r
    norm = torch.sqrt((1.8 * r) ** 2 + b ** 2)
    e_base = dy - 0.8 * r
    e_right = (1.8 * r * dx - b * (dy + r)) / norm
    e_left = (-1.8 * r * dx - b * (dy + r)) / norm
    triangle = torch.maximum(e_base, torch.maximum(e_right, e_left))
    rect1 = torch.maximum(ax - r, ay - r / 3)
    rect2 = torch.maximum(ax - r / 3, ay - r)
    plus = torch.minimum(rect1, rect2)
    ring = (torch.sqrt(dx * dx + dy * dy + 1e-12) - 0.72 * r).abs() - 0.26 * r
    diamond = (ax + ay) / math.sqrt(2) - 0.8 * r
    stack = torch.stack([circle, square, triangle, plus, ring, diamond], dim=1)      # (B, 6, H, W)
    return stack.gather(1, shape.view(-1, 1, 1, 1).expand(-1, 1, stack.size(2), stack.size(3))).squeeze(1)


BG_CONTRAST = 1.0          # block E2: the contrast of the four backgrounds around the mid grey (1 = as in block E1); set with set_bg_contrast


def set_bg_contrast(c):
    """Scale the four background patterns towards the mid grey: value -> 0.5 + c (value - 0.5).  The background factor stays fully determined by the image (and its cross-view information is unchanged), but it
    is harder for a network to read at initialisation (block E2, the learnability intervention).  c = 1 is the world of block E1."""
    global BG_CONTRAST
    assert 0.0 < c <= 1.0
    BG_CONTRAST = float(c)


def _background(bg, xs, ys):
    flat_dark = torch.full_like(xs, 0.12)
    flat_light = torch.full_like(xs, 0.88)
    gradient = 0.5 + 0.3 * ys
    checker = 0.25 + 0.5 * ((torch.floor((xs + 1) * 2) + torch.floor((ys + 1) * 2)) % 2)
    stack = torch.stack([flat_dark, flat_light, gradient, checker], dim=0)           # (4, H, W)
    if BG_CONTRAST != 1.0:
        stack = 0.5 + BG_CONTRAST * (stack - 0.5)
    return stack[bg]                                                                   # (B, H, W)


def render(f, jitter=0.0, noise=0.0, generator=None):
    """(B, 5) integer factors -> (B, 3, 32, 32) float images in [0, 1].  jitter: the object centre moves by a uniform amount in +- jitter; noise: Gaussian pixel noise."""
    device = f.device
    xs, ys = _grid(device)
    shape, colour, pos, scale, bg = (f[:, j] for j in range(5))
    cx = ((pos % 3).float() - 1) * 0.5
    cy = ((pos // 3).float() - 1) * 0.5
    if jitter > 0:
        cx = cx + (torch.rand(cx.shape, device=device, generator=generator) * 2 - 1) * jitter
        cy = cy + (torch.rand(cy.shape, device=device, generator=generator) * 2 - 1) * jitter
    r = (0.22 + 0.08 * scale.float()).view(-1, 1, 1)
    dx = xs.unsqueeze(0) - cx.view(-1, 1, 1)
    dy = ys.unsqueeze(0) - cy.view(-1, 1, 1)
    sdf = _sdf(shape, dx, dy, r)
    alpha = torch.clamp(0.5 - sdf / (2.0 / IMG), 0.0, 1.0).unsqueeze(1)                # anti-aliased coverage
    rgb = _hsv_to_rgb(colour.float() / SIZES["colour"], 0.85, 0.95).view(-1, 3, 1, 1)
    back = _background(bg, xs, ys).unsqueeze(1).expand(-1, 3, -1, -1)
    img = back * (1 - alpha) + rgb * alpha
    if noise > 0:
        img = img + noise * torch.randn(img.shape, device=device, generator=generator)
    return img.clamp(0.0, 1.0)


def two_views(f, eps, generator=None, jitter=JITTER, noise=PIXEL_NOISE):
    """Two independent views of the latent factors f: (x1, x2, f1, f2) with f1, f2 the factors that each view actually shows."""
    f1, f2 = noisy_copy(f, eps, generator), noisy_copy(f, eps, generator)
    return render(f1, jitter, noise, generator), render(f2, jitter, noise, generator), f1, f2


def clean(f):
    """The image of the latent state itself: no factor redrawn, no translation, no pixel noise (the evaluation images)."""
    return render(f, 0.0, 0.0)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# named sharing structures (eps vectors in FACTORS order: shape, colour, pos, scale, bg)
# ----------------------------------------------------------------------------------------------------------------------------------------------
CONDITIONS = {
    # every non-colour factor is noisy in both views (each view redraws it with probability 0.3); the colour is copied
    "colour_shared": {"shape": 0.3, "colour": 0.0, "pos": 0.3, "scale": 0.3, "bg": 0.3},
    # the same, but each view draws its own colour: the colour carries no cross-view information
    "colour_unshared": {"shape": 0.3, "colour": 1.0, "pos": 0.3, "scale": 0.3, "bg": 0.3},
    # everything is copied
    "all_shared": {"shape": 0.0, "colour": 0.0, "pos": 0.0, "scale": 0.0, "bg": 0.0},
    # block E2, a second world: the four other factors are noisier (each view redraws them with probability 0.5)
    "w2_colour_shared": {"shape": 0.5, "colour": 0.0, "pos": 0.5, "scale": 0.5, "bg": 0.5},
    "w2_colour_unshared": {"shape": 0.5, "colour": 1.0, "pos": 0.5, "scale": 0.5, "bg": 0.5},
    # block E3: the class factor (shape) is copied into both views, the colour is drawn separately (the analogue of colour jitter), the others as in block E1
    "w3_class_shared": {"shape": 0.0, "colour": 1.0, "pos": 0.3, "scale": 0.3, "bg": 0.3},
    # block E5: the class factor is copied into both views, colour and position are drawn separately (no cross-view information), size and background eps 0.3: the only informative competitors of the class
    # factor are the (dimmable) background and the nearly invisible size
    "w5_class_only": {"shape": 0.0, "colour": 1.0, "pos": 1.0, "scale": 0.3, "bg": 0.3},
    # block E6: world W5 with the colour copied into both views as well (the analogue of removing the colour augmentation): the class factor and the colour are both shared, the position is drawn
    # separately, size and background eps 0.3
    "w6_colour_shared": {"shape": 0.0, "colour": 0.0, "pos": 1.0, "scale": 0.3, "bg": 0.3},
    # block E7 (pilot first): the pair W5/W6 with the position also shared, a visible shared competitor of the class factor in BOTH worlds: u = colour drawn separately in each view, s = colour copied.
    # pos0 = the position copied into both views (3.17 bit of extra shared information), pos2 = each view redraws it with probability 0.2 (1.30 bit); size and background eps 0.3, the class factor shared
    "w7_pos0_u": {"shape": 0.0, "colour": 1.0, "pos": 0.0, "scale": 0.3, "bg": 0.3},
    "w7_pos0_s": {"shape": 0.0, "colour": 0.0, "pos": 0.0, "scale": 0.3, "bg": 0.3},
    "w7_pos2_u": {"shape": 0.0, "colour": 1.0, "pos": 0.2, "scale": 0.3, "bg": 0.3},
    "w7_pos2_s": {"shape": 0.0, "colour": 0.0, "pos": 0.2, "scale": 0.3, "bg": 0.3},
    # block E8: a world in which the class factor is STRICTLY the better factor (no tie): the class is copied into both views, the colour is shared but noisy (each view redraws it with probability 0.15),
    # position redrawn, size and background eps 0.3.  The information-optimal code needs the class at every V (synth_need.py: delta >= 0.58 bit already at V = 2), while the colour is the factor that the
    # untrained backbone reads (2.57 of 3.00 bit)
    "w8_strict": {"shape": 0.0, "colour": 0.15, "pos": 1.0, "scale": 0.3, "bg": 0.3},
    # block E7 (confirmatory; registered after the pilot): the dose of the position's sharing between the colour-shared world of E6 (pos 1: redrawn) and the pilot worlds (pos 0.2, 0: above), and a world in which the
    # extra shared information sits in factors that the untrained backbone barely reads: size and background copied without noise (information without accessibility); s = colour copied, u = colour drawn separately
    "w7_pos8_s": {"shape": 0.0, "colour": 0.0, "pos": 0.8, "scale": 0.3, "bg": 0.3},
    "w7_pos8_u": {"shape": 0.0, "colour": 1.0, "pos": 0.8, "scale": 0.3, "bg": 0.3},
    "w7_pos5_s": {"shape": 0.0, "colour": 0.0, "pos": 0.5, "scale": 0.3, "bg": 0.3},
    "w7_pos5_u": {"shape": 0.0, "colour": 1.0, "pos": 0.5, "scale": 0.3, "bg": 0.3},
    "w7_inv_s": {"shape": 0.0, "colour": 0.0, "pos": 1.0, "scale": 0.0, "bg": 0.0},
    "w7_inv_u": {"shape": 0.0, "colour": 1.0, "pos": 1.0, "scale": 0.0, "bg": 0.0},
}


def colour_dose(eps_colour):
    d = dict(CONDITIONS["colour_shared"])
    d["colour"] = eps_colour
    return d
