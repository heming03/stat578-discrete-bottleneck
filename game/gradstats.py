"""Per-epoch gradient statistics for the optimisation diagnostics of the extended protocol (Part C2; block OPT in report/REPORT_NOTES.md).

For each named group of parameters (the Sender backbone, the Receiver backbone, the Sender head, the Receiver head) a GradLogger records, over the steps of an epoch,
  norm  the mean L2 norm of the group's gradient,
  cos   the mean cosine between the gradient of a step and the gradient of the previous step (a measure of how consistent successive stochastic gradients are: close to 0 for pure noise,
        positive when the batches agree on the direction),
and nothing else.  Statistics are accumulated on the device and read out once per epoch.  Use:  gl = GradLogger({"sender": params, ...});  after loss.backward(): gl.step();  at the end of an epoch:
row = gl.summary(); gl.reset().
"""
import torch


class GradLogger:
    def __init__(self, groups):
        self.groups = {k: list(v) for k, v in groups.items()}
        self.prev = {}
        self.reset()

    def reset(self):
        self.acc = {n: {"norm": None, "n": 0, "cos": None, "ncos": 0} for n in self.groups}

    @staticmethod
    def _add(slot, key, value):
        slot[key] = value if slot[key] is None else slot[key] + value

    @torch.no_grad()
    def step(self):
        for name, params in self.groups.items():
            gs = [p.grad.detach().flatten() for p in params if p.grad is not None]
            if not gs:
                continue
            g = torch.cat(gs).float()
            a = self.acc[name]
            norm = g.norm()
            self._add(a, "norm", norm)
            a["n"] += 1
            prev = self.prev.get(name)
            if prev is not None:
                denom = norm * prev.norm()
                self._add(a, "cos", torch.where(denom > 0, (g @ prev) / denom.clamp_min(1e-30), torch.zeros_like(denom)))
                a["ncos"] += 1
            self.prev[name] = g

    def summary(self):
        out = {}
        for name, a in self.acc.items():
            out[name + "_norm"] = float(a["norm"] / a["n"]) if a["n"] else float("nan")
            out[name + "_cos"] = float(a["cos"] / a["ncos"]) if a["ncos"] else float("nan")
        return out
