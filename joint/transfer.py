"""Counterfactual comparisons using one frozen projection. No simulator imports."""

import argparse
import json
import hashlib
from pathlib import Path

import torch

from joint.mathops import STREAM, encoder, solve, stats, mse
from joint.run import load, save


@torch.no_grad()
def compare(x, y, z, t, baseline, combined, k):
    """x,y are added support rows. z,t are independent target queries."""
    # C = Z K^-1 X^T. Chunk or use trace(C C^T) to avoid a large pairwise matrix.
    a = torch.linalg.solve(k, z.T).T
    residual = y - x @ combined
    coupling = ((a @ (x.T @ x)) * a).sum().clamp_min(0) / (len(x) * len(z))
    change = z @ (combined - baseline)
    predicted = a @ (x.T @ residual)
    torch.testing.assert_close(change, predicted, atol=1e-8, rtol=1e-6)
    before = t - z @ baseline
    alignment = 2 * (before * change).sum(-1).mean()
    shift = change.square().sum(-1).mean()
    gain = mse(z @ baseline, t) - mse(z @ combined, t)
    torch.testing.assert_close(gain, alignment - shift)
    return {
        name: value.item()
        for name, value in dict(
            coupling=coupling,
            residual_mse=residual.square().sum(-1).mean(),
            shift=shift,
            alignment=alignment,
            gain=gain,
            identity_max_error=(change - predicted).abs().max(),
            condition=torch.linalg.cond(k),
        ).items()
    }


def split(data, seed):
    ids = data["demo"].unique(sorted=True)
    if len(ids) < 3:
        raise ValueError("Need at least 3 distinct demonstrations")
    ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))]
    held = max(1, len(ids) // 5)
    return ids[:-held], ids[-held:]


@torch.no_grad()
def analyze(root, arm, device):
    out = root / arm
    if not (out / "DONE").exists():
        raise RuntimeError("Finish fit first")
    cfg = json.loads((out / "config.json").read_text())
    meta = load(root / "manifest.pt")
    if cfg["manifest"] != meta:
        raise ValueError("Wrong cache")
    lam = cfg["lam"]
    net = encoder(meta["width"], cfg["p"])
    net.load_state_dict(load(out / "projection.pt"))
    net.to(device).eval()
    eye = torch.eye(cfg["p"], dtype=torch.double, device=device)
    rows = {}
    splits = {}
    for task in "ABCDE":
        data = load(root / f"{task}.pt")
        train, test = split(data, cfg["seed"] * 1000 + ord(task))
        splits[task] = dict(train=train.tolist(), test=test.tolist())
        x = torch.cat(
            [net(h.to(device).float()).double() for h in data["h"].split(4096)]
        )
        rows[task] = (x, data["y"].to(device).double(), data["demo"].to(device))

    def get(task, ids):
        x, y, d = rows[task]
        mask = torch.isin(d, torch.tensor(ids, device=device))
        return x[mask], y[mask]

    def join(tasks, part):
        return tuple(
            torch.cat(a) for a in zip(*(get(t, splits[t][part]) for t in tasks))
        )

    def fit(x, y):
        return solve(*stats(x, y), lam)

    diagnostics = {}
    for omitted, retained in [("B", "AC"), ("E", "ACD")]:
        x, y = join(omitted, "train")
        r, s = join(retained, "train")
        wr = fit(r, s)
        wf = fit(torch.cat([x, r]), torch.cat([y, s]))
        for target in retained:
            z, t = join(target, "test")
            diagnostics[f"delete-{omitted}-on-{target}"] = compare(
                x, y, z, t, wr, wf, r.T @ r + lam * eye
            )
    # Paired simulator plans use full original data for full stream, nested subsets
    # for few-shot acquisition. The offline diagnostics always reserve test demos.
    plans = {}

    def plan(label, task, w):
        plans[f"{label}-{task}"] = w.cpu()

    if arm == "E5C":
        isolated = {a: fit(*rows[a][:2]) for a in rows}
        for i, (active, seen) in enumerate(STREAM):
            for task in seen:
                plan(
                    "B1" + str(i),
                    task,
                    isolated[task]
                    if task in active
                    else torch.zeros_like(isolated[task]),
                )
    for task, prior in [("D", "AC"), ("E", "ACD")]:
        x, y = join(prior, "train")
        z, t = join(task, "test")
        ids = splits[task]["train"]
        if arm == "E5C":
            px, py = tuple(torch.cat(v) for v in zip(*(rows[a][:2] for a in prior)))
        for n in sorted({0, 1, 5, 10, 20, len(ids)}):
            if n > len(ids):
                continue
            a, b = get(task, ids[:n]) if n else (z[:0], t[:0])
            isolated_w = fit(a, b)
            combined = fit(torch.cat([a, x]), torch.cat([b, y]))
            diagnostics[f"add-{task}-{n}"] = compare(
                x, y, z, t, isolated_w, combined, a.T @ a + lam * eye
            )
            if arm == "E5C" and n in (0, 1, 5, 10, 20):
                plan(f"shared{n}", task, fit(torch.cat([a, px]), torch.cat([b, py])))
                plan(f"solo{n}", task, isolated_w)
    summary = dict(
        splits=splits,
        diagnostics=diagnostics,
        projection_sha256=hashlib.sha256(
            (out / "projection.pt").read_bytes()
        ).hexdigest(),
    )
    (out / "transfer.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    if plans:
        save(plans, out / "extra.pt")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    analyze(**vars(args))
