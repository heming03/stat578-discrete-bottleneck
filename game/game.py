"""Referential game with a V-symbol message: two CIFAR ResNet-18s that talk only through the message.

    Sender    sees one view of the target image and emits ONE symbol out of V.
    Receiver  sees another view of every image in the batch and must pick the target among the candidates.

The loss is a contrastive cross-entropy over cosine scores (InfoNCE) whose only supervised channel is the
message.  We follow Dessi, Kharitonov & Baroni (2021): linear heads, Gumbel-Softmax at temperature `tau`,
cosine scores at temperature 0.1.  One change: the symbol is HARD in the forward pass (straight-through), so
at most log V nats cross the channel during training, not only at test time.

Modes
-----
discrete    h_S -> Linear(512, V) -> straight-through Gumbel-Softmax -> embedding E (V x d)
continuous  h_S -> Linear(512, d): the same game with a d-dimensional vector as the message (V = infinity)
            quant="sign" cuts that vector to k = d BITS: the Receiver gets sign(z) in {-1, +1}^k and the gradient of z
            (identity straight-through), so at most 2^k different messages cross the channel.  quant="sigmoid" sends the
            same bits but with the gradient of the symbol recipe: each bit is a two-way symbol with the softmax-Jacobian
            straight-through (tau = 1) and the usage-balance loss, i.e. the recipe on a product vocabulary of 2^k symbols

The Sender head has no hidden layer on purpose: the loss then reaches the backbone's output only through
the rows of the head, so dL/dh lies in a (V-1)-dimensional subspace (tests.py checks this).
"""
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MP1 = os.path.normpath(os.environ.get("MP1_DIR") or os.path.join(HERE, "..", "..", "miniproject1"))      # the folder `miniproject1` next to this repository, or MP1_DIR
MP1_DATA = os.path.join(MP1, "data")
if not os.path.isfile(os.path.join(MP1, "models.py")):
    raise ModuleNotFoundError("game.py needs four small modules of Mini-Project 1 (models.py, data.py, device.py, metrics.py: the CIFAR ResNet-18, the CIFAR-10 pipeline and augmentations, "
                              "the device choice and the effective rank), and they are not in %s. Put the Mini-Project 1 folder there (a folder `miniproject1` next to this repository) "
                              "or set MP1_DIR=<folder>. See README.md, 'Retraining'. The figures, the audits and the gate tests do not need it." % MP1, name="models")
sys.path.insert(0, MP1)                       # Mini-Project 1: CIFAR ResNet-18, data, metrics, device
from models import cifar_encoder              # noqa: E402
from small_encoder import small_encoder       # noqa: E402  (the synthetic world's backbone)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_one_gpu(device):
    """Refuse to start unless exactly one GPU is visible: choose the card with CUDA_VISIBLE_DEVICES=<index>."""
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise SystemExit("expected exactly one visible GPU, found %d: set CUDA_VISIBLE_DEVICES=<index>"
                         % torch.cuda.device_count())


def candidate_mask(batch, n_cand, device):
    """(batch, batch) bool. Row i is True on its target i and on n_cand - 1 other random columns."""
    keys = torch.rand(batch, batch, device=device)
    keys.fill_diagonal_(-1.0)                                    # the target always makes the cut
    idx = keys.topk(n_cand, dim=1, largest=False).indices
    return torch.zeros(batch, batch, dtype=torch.bool, device=device).scatter_(1, idx, True)


class FixedView(nn.Module):
    """A fixed (not learned) colour-space split in front of a backbone, so that the two agents can see different things while the data pipeline, the
    readouts and the probes stay exactly as they are (every caller still hands in normalised RGB).
      rgb     the image itself (no wrapper is built for it: old checkpoints load unchanged)
      lum     luminance Y = 0.299 R + 0.587 G + 0.114 B, repeated on the three channels: a grayscale picture
      chroma  the colour-difference image (R - Y, G - Y, B - Y): the colours with the luminance taken out
    Block X (heterogeneous parties): the Sender sees `lum`, the Receiver `chroma`; they cannot share weights and share no pixel."""

    LUM = (0.299, 0.587, 0.114)
    MEAN_Y, STD_Y, STD_C = 0.4809, 0.24, 0.10

    def __init__(self, backbone, kind):
        super().__init__()
        assert kind in ("lum", "chroma")
        import data                                          # Mini-Project 1 (on the path since the top of this file)
        self.backbone, self.kind = backbone, kind
        self.register_buffer("mean", torch.tensor(data.CIFAR_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(data.CIFAR_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("w", torch.tensor(self.LUM).view(1, 3, 1, 1), persistent=False)

    def convert(self, x):
        rgb = x * self.std + self.mean
        y = (rgb * self.w).sum(1, keepdim=True)
        if self.kind == "lum":
            return ((y - self.MEAN_Y) / self.STD_Y).expand(-1, 3, -1, -1)
        return (rgb - y) / self.STD_C

    def forward(self, x):
        return self.backbone(self.convert(x))


class Game(nn.Module):
    """emit: how the symbol is produced while training (test time is always the argmax)
         sample   Gumbel noise, hard one-hot forward, soft backward          (straight-through; the default)
         argmax   no noise: hard argmax forward, the same soft backward
         relaxed  the soft Gumbel-Softmax vector itself, as in Dessi et al.  (leaks more than log V bits)
       balance: weight of the usage-balance loss  V * sum_v f_v P_v  (f_v: share of images whose symbol is v,
         P_v: mean soft probability of v; minimal when both are uniform, as in mixture-of-experts routers).
       balance_mode: "all" lets its gradient reach the whole head and the backbone; "bias" lets it reach only the
         per-symbol biases (thresholds), so the backbone is shaped by the game alone.
       quant: "none", "sign" or "sigmoid" (continuous mode only): the quantised-message controls.  The k = msg_dim
         coordinates of the continuous message become k bits in the forward pass, so the channel has a finite capacity
         (2^k messages).  "sign": the backward pass is the identity (the continuous arm with a quantiser).  "sigmoid":
         the backward pass is the derivative of tanh(z/2) = 2 sigmoid(z) - 1, the softmax Jacobian of a two-way symbol.
         With either, `balance` > 0 adds the usage-balance loss of each bit, averaged over the bits (sigmoid with balance
         0.01 is the symbol recipe factorised into k binary symbols); the two choices are independent.  "clip": the
         identity inside |z| <= 1 and zero outside (the clipped straight-through estimator of binarised networks).
       n_symbols: (discrete mode) the message is n_symbols independent symbols of `vocab` values each, every one with its
         own softmax, straight-through and balance loss, so 2^k messages can be sent as one symbol (n_symbols = 1,
         vocab = 2^k), as k bits (vocab = 2, with --quant sigmoid) or anything in between.
       bit_embed: (a quantised message only) how the Receiver reads the k bits.  "none": the k signs are compared directly with
         the Receiver's k-dimensional projection of a candidate.  "linear" / "mlp": the signs go through a learned map to 128
         dimensions first (a linear layer, or k -> 256 -> 128 with a ReLU), as a symbol goes through its embedding, so the
         scoring space has the same dimension as in the symbol channel; the Sender's side is unchanged."""

    def __init__(self, mode="discrete", vocab=2048, msg_dim=128, tau=5.0, temperature=0.1,
                 emit="sample", balance=0.0, balance_mode="bias", head="linear", quant="none", n_symbols=1, bit_embed="none", views="rgb", arch="resnet18"):
        super().__init__()
        assert views in ("rgb", "lumchroma", "lum"), views
        assert arch in ("resnet18", "small"), arch
        assert mode in ("discrete", "continuous") and emit in ("sample", "argmax", "relaxed")
        assert balance_mode in ("all", "bias") and head in ("linear", "mlp")
        assert quant in ("none", "sign", "sigmoid", "clip") and (quant == "none" or mode == "continuous")
        assert n_symbols == 1 or (mode == "discrete" and head == "linear" and emit in ("sample", "argmax")
                                  and (balance == 0 or balance_mode == "all")), "several symbols: linear head, balance on all"
        assert bit_embed in ("none", "linear", "mlp") and (bit_embed == "none" or (mode == "continuous" and quant != "none")), \
            "bit_embed needs a quantised message"
        assert quant != "none" or balance == 0 or mode == "discrete", "the balance loss needs symbols or bits"
        assert quant == "none" or balance == 0 or balance_mode == "all", "the bit-balance loss reaches the whole head"
        assert head == "linear" or balance_mode == "all" or balance == 0, "bias-only balancing needs the linear head"
        self.mode, self.vocab, self.msg_dim, self.n_symbols = mode, vocab, msg_dim, n_symbols
        self.tau, self.temperature = tau, temperature
        self.emit, self.balance, self.balance_mode, self.quant = emit, balance, balance_mode, quant
        self.fast = False                                    # see set_fast
        # Both backbones are built before any head, so a seed fixes them whatever V and the mode are.
        make = cifar_encoder if arch == "resnet18" else small_encoder
        self.arch = arch
        self.sender, feat = make()
        self.receiver, _ = make()
        self.views = views                                   # block X: what each agent sees (rgb: both see the image, as always)
        if views == "lumchroma":
            self.sender, self.receiver = FixedView(self.sender, "lum"), FixedView(self.receiver, "chroma")
        elif views == "lum":
            self.sender, self.receiver = FixedView(self.sender, "lum"), FixedView(self.receiver, "lum")
        self.bit_embed = bit_embed
        self.recv_head = nn.Linear(feat, 128 if bit_embed != "none" else msg_dim)
        self.bit_net = None
        if mode == "discrete":
            # "mlp" puts one hidden layer between the backbone and the V-way softmax (the classic projection head);
            # Lemma 1 then no longer confines dL/dh to V-1 directions.
            width = n_symbols * vocab
            self.send_head = (nn.Linear(feat, width) if head == "linear" else
                              nn.Sequential(nn.Linear(feat, feat), nn.ReLU(inplace=True), nn.Linear(feat, width)))
            self.embed = nn.Linear(width, msg_dim, bias=False)   # the Receiver's embedding of a symbol (of the symbols)
        else:
            self.send_head = nn.Linear(feat, msg_dim)
            if bit_embed == "linear":
                self.bit_net = nn.Linear(msg_dim, 128, bias=False)
            elif bit_embed == "mlp":
                self.bit_net = nn.Sequential(nn.Linear(msg_dim, 256), nn.ReLU(inplace=True), nn.Linear(256, 128))

    def _read_bits(self, bits):
        """The Receiver's reading of the bits: themselves, or their learned embedding (bit_embed)."""
        return bits if self.bit_net is None else self.bit_net(bits)

    def _emit(self, logits, train):
        """Logits -> (message in the Receiver's space, the symbol vector m or None). train=False: test-time argmax."""
        if self.mode == "continuous":
            if self.quant != "none":                                        # k bits: a corner of the cube {-1, +1}^k
                bits = (logits >= 0).to(logits.dtype) * 2 - 1
                if not train:
                    return self._read_bits(bits), None
                if self.quant == "sign":                                             # backward: identity
                    soft = logits
                elif self.quant == "sigmoid":                                        # backward: softmax Jacobian of a bit
                    soft = torch.tanh(logits / 2)
                else:                                                                # backward: identity inside |z| <= 1
                    soft = logits.clamp(-1.0, 1.0)
                return self._read_bits(bits + (soft - soft.detach())), None          # forward: exactly the bits
            return logits, None
        logits = self._factors(logits)                                      # (B, V), or (B, n_symbols, V)
        hard = F.one_hot(logits.argmax(-1), self.vocab).to(logits.dtype)
        if not train:
            m = hard
        elif self.emit == "sample":
            m = F.gumbel_softmax(logits, tau=self.tau, hard=True)           # forward: one-hot; backward: soft
        elif self.emit == "argmax":
            soft = F.softmax(logits / self.tau, dim=-1)
            m = hard + soft - soft.detach()                                 # forward: argmax; backward: soft
        else:
            m = F.gumbel_softmax(logits, tau=self.tau, hard=False)          # the relaxed vector, no bottleneck
        return self.embed(m.reshape(m.size(0), -1)), m

    def _factors(self, logits):
        """(B, n_symbols * V) -> (B, n_symbols, V) when the message has several symbols, else the logits unchanged."""
        return logits.view(logits.size(0), self.n_symbols, self.vocab) if self.n_symbols > 1 else logits

    def message(self, h, sample=True):
        """Sender features -> message in the Receiver's space, (B, d). sample=False is the test-time argmax."""
        return self._emit(self.send_head(h), sample)[0]

    def symbols(self, h):
        """The test-time symbol, (B,); with several symbols (B, n_symbols)."""
        assert self.mode == "discrete"
        return self._factors(self.send_head(h)).argmax(-1)

    def joint_codes(self, h):
        """One integer per image naming the whole message, sum_j symbol_j * V^j (only while V^n_symbols fits an int64)."""
        sym = self.symbols(h)
        if self.n_symbols == 1:
            return sym
        assert self.vocab ** self.n_symbols < 2 ** 62
        weights = self.vocab ** torch.arange(self.n_symbols, device=sym.device)
        return (sym * weights).sum(-1)

    def codes(self, h):
        """(B, k) bool: the bits a quantised message sends (the test-time message, whatever the training noise)."""
        assert self.quant != "none"
        return self.send_head(h) >= 0

    def scores(self, msg, h_recv):
        """(B, B): row i = message about image i against the embedding of every candidate."""
        z = self.recv_head(h_recv)
        return F.normalize(msg, dim=-1) @ F.normalize(z, dim=-1).T / self.temperature

    def loss(self, h_send, h_recv, n_cand=None):
        """Contrastive loss and in-batch accuracy, from backbone features."""
        logits = self.send_head(h_send)
        msg, m = self._emit(logits, train=True)
        scores = self.scores(msg, h_recv)
        b = scores.size(0)
        if n_cand is not None and n_cand < b:
            scores = scores.masked_fill(~candidate_mask(b, n_cand, scores.device), float("-inf"))
        target = torch.arange(b, device=scores.device)
        loss = F.cross_entropy(scores, target)
        if self.balance > 0 and self.quant != "none":                            # the balance loss of each bit (V = 2), averaged
            f = (logits.detach() >= 0).float().mean(0)                           # share of images that send a 1 on each bit
            p = torch.sigmoid(logits).mean(0)                                    # the same share, soft and differentiable
            loss = loss + self.balance * 2 * (f * p + (1 - f) * (1 - p)).mean()
        if self.balance > 0 and m is not None:
            f = F.one_hot(m.detach().argmax(-1), self.vocab).float().mean(0)     # hard usage of each symbol
            bal = self._factors(logits)
            if self.balance_mode == "bias":                                      # same values, gradient to the bias only
                bal = logits.detach() + (self.send_head.bias - self.send_head.bias.detach())
            p = F.softmax(bal, dim=-1).mean(0)                                   # soft usage, differentiable
            loss = loss + self.balance * self.vocab * (f * p).sum(-1).mean()     # (mean over the symbols of one message)
        return loss, (scores.argmax(1) == target).float().mean()

    def set_fast(self, on=True):
        """Training speed-up: both backbones run in bf16 autocast with channels_last; the heads, the scores and
        the loss stay in float32.  Evaluation and readouts never use it."""
        self.fast = on
        fmt = torch.channels_last if on else torch.contiguous_format
        self.sender.to(memory_format=fmt)
        self.receiver.to(memory_format=fmt)

    def forward(self, x1, x2, n_cand=None):
        if self.fast:
            x1, x2 = (x.contiguous(memory_format=torch.channels_last) for x in (x1, x2))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.fast):
            h_send, h_recv = self.sender(x1), self.receiver(x2)
        return self.loss(h_send.float(), h_recv.float(), n_cand)


def build_game(cfg):
    return Game(cfg["mode"], cfg["vocab"], cfg["msg_dim"], cfg["tau"], cfg["temperature"],
                cfg.get("emit", "sample"), cfg.get("balance", 0.0), cfg.get("balance_mode", "bias"),
                cfg.get("head", "linear"), cfg.get("quant", "none"), cfg.get("n_symbols", 1), cfg.get("bit_embed", "none"), cfg.get("views", "rgb"), cfg.get("arch", "resnet18"))
