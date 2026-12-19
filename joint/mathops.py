"""Differentiable ridge regression and deletion-aware projection training."""

import torch
from torch import nn

ARMS = ("E0", "E3", "E5", "E6")
STUDY = (*ARMS, "E5C", "E5W", "E6C")
STREAM = (
    ("ABC", "ABC"),
    ("AC", "ABC"),
    ("ACD", "ABCD"),
    ("ACDE", "ABCDE"),
    ("ACD", "ABCDE"),
)
AUX = "FGHIJ"


def encoder(width, p):
    return nn.Sequential(nn.Linear(width, 512), nn.GELU(), nn.Linear(512, p))


def stats(x, y):
    return x.T @ x, x.T @ y


def solve(s, t, lam=1.0):
    if lam <= 0:
        raise ValueError("lambda must be positive")
    k = s + lam * torch.eye(len(s), device=s.device, dtype=s.dtype)
    return torch.cholesky_solve(t, torch.linalg.cholesky(k))


class Ledger:
    """Only active task records. Never add regularization to an individual record."""

    def __init__(self):
        self.records = {}

    def add(self, key, pair):
        if key in self.records:
            raise ValueError("Duplicate task")
        s, t = pair
        if not self.records:
            self.s, self.t = torch.zeros_like(s), torch.zeros_like(t)
        self.records[key] = s.clone(), t.clone()
        self.s += s
        self.t += t

    def remove(self, key):
        s, t = self.records.pop(key)
        self.s -= s
        self.t -= t
        if not self.records:
            self.s.zero_()
            self.t.zero_()


def mse(a, b):
    return (a - b).square().sum(-1).mean()


@torch.no_grad()
def importance(x, y, w, method):
    if method == "gradient":
        return (x * (2 * (x @ w - y) @ w.T)).abs().mean(1)
    if method in ("contribution", "weighted"):
        return x.abs().mean(1) * w.norm(dim=1)
    raise ValueError(method)


@torch.no_grad()
def intervention(x, y, w, omitted, fraction, threshold, random, rng, method="gradient"):
    scores = importance(x, y, w, method)
    own = scores[omitted]
    others = torch.cat((scores[:omitted], scores[omitted + 1 :])).mean(0)
    ratio = own / (own + others + 1e-12)
    if method == "weighted":
        ratio = ratio * own
    candidates = torch.where(own > threshold)[0]
    count = min(len(candidates), int(fraction * len(own)))
    chosen = candidates[ratio[candidates].topk(count).indices]
    if random:
        chosen = torch.randperm(len(own), generator=rng)[:count].to(x.device)
    keep = torch.ones_like(own)
    keep[chosen] = 0
    return keep


def episode(
    x,
    y,
    z,
    target,
    omitted,
    arm,
    rng=None,
    lam=1.0,
    alpha=1.0,
    beta=0.1,
    fraction=0.25,
    threshold=1e-8,
    fixed=None,
):
    """Inputs have axes [goal, rows, feature or velocity]. Returns loss and diagnostics."""
    if arm not in STUDY[1:] or not 0 <= fraction <= 1:
        raise ValueError("Invalid episode configuration")
    retain = [i for i in range(len(x)) if i != omitted]

    def fit(a, b):
        return solve(*stats(a.flatten(0, 1), b.flatten(0, 1)), lam)

    wf = fit(x, y)
    wr = fit(x[retain], y[retain])
    gamma = 0.0 if arm == "E3" else 0.5
    keep = (
        fixed
        if fixed is not None
        else intervention(
            x,
            y,
            wf,
            omitted,
            fraction if gamma else 0,
            threshold,
            arm in ("E6", "E6C"),
            rng,
            {"E5C": "contribution", "E6C": "contribution", "E5W": "weighted"}.get(
                arm, "gradient"
            ),
        )
    )
    f, r, masked = z @ wf, z[retain] @ wr, (z[retain] * keep) @ wr
    full, ret = mse(f, target), mse(r, target[retain])
    mask, shift = mse(masked, target[retain]), mse(f[retain], r)
    loss = full + alpha * ((1 - gamma) * ret + gamma * mask) + beta * shift
    with torch.no_grad():
        harm = (
            ((z * keep @ wf - target).square() - (f - target).square()).sum(-1).mean(1)
        )
        gap = harm[omitted] - harm[retain].mean()
    return loss, dict(
        full=full,
        retained=ret,
        masked=mask,
        shift=shift,
        gap=gap,
        hidden=(keep == 0).sum(),
    )
