"""Task-local few-shot ridge contexts on the frozen F-J checkpoint."""

import os
import random
import sys
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.extended import SOURCE, Proprio
from joint.ft_ridge import TASKS, score, summarize
from joint.groot import checkpoint_digest
from joint.mathops import stats
from joint.run import load
from joint.x5_checks import baseline, compare, verified_source
from joint.xstudy import bank, task_data
from vlu.tasks import instruction

SHOTS = (1, 2, 5, 10, 20)


def support(split, k, n):
    ids = sorted(split[k])
    test = split["test"][k]
    if n not in SHOTS or len(ids) != 20 or len(test) != 4 or len(set(ids + test)) != 24:
        raise ValueError("Invalid support or overlapping split")
    random.Random(7100 + ord(k)).shuffle(ids)
    return ids[:n]


def adapt(d, z, t, ids):
    # Select complete episodes, never prefixes of action chunks.
    mask = torch.isin(d["demo"], torch.tensor(ids))
    if set(d["demo"][mask].tolist()) != set(ids):
        raise ValueError("Incomplete support")
    mask = mask.to(z.device)
    times = t[mask]
    counts = times.bincount(minlength=4).tolist()
    if len(counts) != 4 or min(counts) == 0:
        raise ValueError(f"Missing support bins {counts}")
    z = z[mask]
    y = d["y"][mask.cpu()].to(z)
    blocks = [stats(z[times == i], y[times == i]) for i in range(4)]
    return bank({"context": blocks}, "X5")["shared"], counts


class Context(Proprio):
    def prompt(self, text):
        super().prompt(text)
        # Use the supplied task instruction, never the rollout ID or outcome.
        self.route = text


def fit(src, timed, meta, text, selected, device):
    heads, errors, counts = {}, {}, {}
    for k in TASKS:
        d, z, t = task_data(timed, meta, src, k, "X5", text, False, device)
        w, counts[k] = adapt(d, z, t, selected[k])
        del d, z, t
        d, z, t = task_data(timed, meta, src, k, "X5", text, True, device)
        pred = torch.empty_like(d["y"], device=device, dtype=torch.double)
        for i in range(4):
            pred[t == i] = z[t == i] @ w[i]
        errors[k] = score(d, pred.cpu())
        heads[instruction(k)] = w.float()
        print("CONTEXT", k, selected[k], counts[k], errors[k], flush=True)
        del d, z, t
    errors["macro"] = sum(errors.values()) / len(TASKS)
    return heads, errors, counts


def main(root, n):
    if os.getenv("JOINT_ADAPTER"):
        raise ValueError("Expected frozen F-J model")
    src, weights, meta, plan = verified_source(root)
    timed = root.parent / f"xstudy-{SOURCE[:10]}" / "timed"
    run(root, n, src, timed, weights, meta, plan, src, os.environ["X7_REV"], Context)


def run(root, n, src, timed, weights, meta, plan, reference, revision, context):
    from joint.frozen import replay

    ref = baseline(reference)
    selected = {k: support(meta["selection"], k, n) for k in TASKS}
    out = root / f"n{n}"
    out.mkdir(exist_ok=True)
    pin(
        out / "plan.json",
        {
            "revision": revision,
            "original": plan,
            "shots": n,
            "support": selected,
            "test": meta["selection"]["test"],
            "reference": checkpoint_digest(reference / "results.json"),
            "ridge_lambda": 1.0,
        },
    )
    text = {k: v.cuda() for k, v in load(src / "codes.pt").items()}
    heads, errors, counts = fit(src, timed, meta, text, selected, "cuda")
    write(out / "heldout.json", errors)
    write(out / "counts.json", counts)
    print("HELDOUT", errors)
    # Keep only ephemeral contexts in memory. No persistent fit or updates.
    hook = context("X5", heads, text, meta, out)
    hook.matrix = load(src / "matrix.pt").cuda()
    hook.net = hook.mapped
    for k in TASKS:
        for i in range(3, 13):
            if not (out / f"energy-{ord(k) * 100 + i}.json").exists():
                (out / "rollouts" / f"ft-{k}-{i:02}.json").unlink(missing_ok=True)
    os.environ.update(JOINT_RESET_START="3", JOINT_DRAWER_PROBE="0")
    replay(
        out,
        {"seed": 0, "manifest": meta},
        TASKS,
        weights,
        correction=hook,
        resets=10,
        isolated=True,
    )
    hook.flush()
    summarize(out, 10, True, start=3)
    write(out / "paired.json", compare(ref, baseline(out)))
    print("COMPLETE X7", n)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
