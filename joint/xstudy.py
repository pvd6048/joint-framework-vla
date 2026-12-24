"""Matched acquisition on frozen auxiliary GR00T. All target statistics are separable."""

import fcntl
import math
import os
import sys
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.ft_ridge import RESETS, TASKS, Measured, read, rows, score, summarize
from joint.groot import base, capture, matches
from joint.mathops import solve, stats
from joint.paired_diag import study
from joint.run import load, save
from vlu.tasks import instruction

ARMS = ("X1", "X2", "X3", "X4")
LANG = ("X2", "X4", "X5")
TIMED = ("X3", "X4", "X5")


def bins(t, buckets):
    if buckets < 4 or (t < 0).any() or (t > buckets).any():
        raise ValueError("Invalid GR00T time")
    return (4 * t.long() // buckets).clamp_max(3)


def codes(model, processor, width):
    """Frozen, uncontextualized token means. Never center over the target set."""
    table = model.backbone.model.get_input_embeddings().weight.detach()
    rng = torch.Generator().manual_seed(817)
    proj = torch.randn(table.shape[1], width, generator=rng)
    out = {}
    for k in TASKS:
        text = instruction(k)
        ids = processor.processor.tokenizer.encode(text, add_special_tokens=False)
        vec = table[ids].float().mean(0).cpu() @ proj
        if not (vec.norm() > 0):
            raise ValueError("Empty text embedding")
        out[text] = vec / vec.norm()
    if len(out) != len(TASKS) or len(
        torch.stack(list(out.values())).unique(dim=0)
    ) != len(TASKS):
        raise ValueError("Indistinguishable instructions")
    return out


def features(h, code):
    if code is None:
        return h
    e = code.expand_as(h)
    return torch.cat((h, e, h * e * math.sqrt(h.shape[-1])), -1)


def recover(model, proc, cfg, k, train, test, horizon):
    """Capture features, residuals and flow bins together on the original frame split."""
    from vlu.data import load_demos, make_sample

    demos = load_demos(cfg, (k,))[k]
    frames = torch.cat([train["frames"], test["frames"]]).tolist()
    head = model.action_head
    times, hs, ys = [], [], []
    for data in (train, test):
        if not torch.equal(
            data["frames"][:, 0].repeat_interleave(horizon), data["demo"]
        ):
            raise ValueError("Frame and demo mismatch")

    def observe(module, args):
        times.append(bins(args[1].detach().cpu(), head.num_timestep_buckets))

    handle = head.action_encoder.register_forward_pre_hook(observe)
    try:
        for i in range(0, len(frames), 2):
            torch.manual_seed((5 + TASKS.index(k)) * 100000 + i)
            batch = [make_sample(proc, cfg, demos, *row) for row in frames[i : i + 2]]
            h, y = capture(model, dict(proc.collator(batch)["inputs"]), horizon)
            if len(times) != i // 2 + 1 or times[-1].shape != (len(batch),):
                raise ValueError("Time hook mismatch")
            if h.shape[:2] != (len(batch), horizon) or y.shape[:2] != h.shape[:2]:
                raise ValueError("Unexpected captured shape")
            hs.append(h.flatten(0, 1))
            ys.append(y.flatten(0, 1))
    finally:
        handle.remove()
    full = {
        "h": torch.cat(hs),
        "y": torch.cat(ys),
        "time": torch.cat(times).repeat_interleave(horizon),
    }
    if any(not torch.isfinite(v).all() for v in full.values()):
        raise ValueError("Nonfinite capture")
    result = []
    start = 0
    for old in (train, test):
        end = start + len(old["demo"])
        part = {key: v[start:end].clone() for key, v in full.items()}
        for key in ("h", "y"):
            if part[key].shape != old[key].shape:
                raise ValueError("Changed layout")
            diff = part[key].float() - old[key].float()
            print(
                "DRIFT",
                k,
                len(result),
                key,
                "rms",
                diff.square().mean().sqrt().item(),
                "max",
                diff.abs().max().item(),
            )
        result.append({**part, "demo": old["demo"], "frames": old["frames"]})
        start = end
    return result


def prepare(out, folder, meta, weights, arm):
    if arm == "X1":
        return
    model, proc, cfg = base(0, weights)
    if model.action_head.num_inference_timesteps != 4:
        raise ValueError("Expected four flow steps")
    if arm in LANG:
        save(codes(model, proc, meta["width"]), out / "codes.pt")
    if arm in TIMED:
        cache = out.parent / "timed"
        cache.mkdir(exist_ok=True)
        for k in TASKS if arm == "X3" else TASKS[::-1]:
            with (cache / f"{k}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                path = cache / f"{k}.pt"
                held = cache / f"held-{k}.pt"
                if path.exists() and held.exists():
                    print("REUSE", k, flush=True)
                    continue
                train, test = recover(
                    model,
                    proc,
                    cfg,
                    k,
                    rows(folder, meta, k),
                    rows(folder, meta, k, True),
                    meta["horizon"],
                )
                save(test, held)
                save(train, path)
                print(
                    "TIMES",
                    k,
                    [d["time"].bincount(minlength=4).tolist() for d in (train, test)],
                    flush=True,
                )


def bank(records, arm, omit=None):
    # Canonical sum over active blocks avoids subtractive cancellation.
    active = sorted(set(records) - ({omit} if omit is not None else set()))
    if not active:
        return {}
    groups = {k: [k] for k in active} if arm == "X1" else {"shared": active}
    weights = {}
    for key, group in groups.items():
        ws = []
        for i in range(4 if arm in TIMED else 1):
            g, b = (sum(records[k][i][j] for k in group) for j in (0, 1))
            w = solve(g, b, 1.0)
            err = (g @ w + w - b).norm() / b.norm().clamp_min(1e-12)
            if not torch.isfinite(err) or err > 1e-7:
                raise ArithmeticError(f"Normal equation residual {err}")
            ws.append(w)
        weights[key] = torch.stack(ws)
    return weights


def task_data(folder, meta, out, k, arm, text, test, device):
    d = rows(folder, meta, k, test)
    z = features(
        d["h"].float().to(device), text[instruction(k)] if arm in LANG else None
    )
    if arm == "X5":
        from joint.extended import augment

        p = (
            load(out / f"state-{k}.pt")[int(test)]
            .to(device)
            .repeat_interleave(meta["horizon"], 0)
        )
        z = augment(z, d["h"].float().to(device), p, load(out / "matrix.pt").to(device))
    t = (
        d["time"].to(device)
        if arm in TIMED
        else torch.zeros(len(z), device=device, dtype=torch.long)
    )
    count = 4 if arm in TIMED else 1
    if (
        t.shape != (len(z),)
        or t.min() < 0
        or t.max() >= count
        or (not test and t.unique().numel() != count)
    ):
        raise ValueError(f"Missing or invalid flow bins {k}")
    return d, z.double(), t


def fit(out, folder, meta, arm, baseline, device="cuda"):
    text = (
        {s: v.to(device) for s, v in load(out / "codes.pt").items()}
        if arm in LANG
        else {}
    )
    records = {}
    for k in TASKS:
        d, z, t = task_data(folder, meta, out, k, arm, text, False, device)
        y = d["y"].to(device).double()
        records[k] = [
            stats(z[t == i], y[t == i]) for i in range(4 if arm in TIMED else 1)
        ]
        save(records[k], out / f"stats-{k}.pt")
        print("STATS", k, t.bincount().tolist(), flush=True)
    weights = bank(records, arm)
    save(weights, out / "fit.pt")
    if arm in TIMED:
        pooled = {
            k: [tuple(sum(r[j] for r in rec) for j in (0, 1))]
            for k, rec in records.items()
        }
        control = bank(pooled, "X2")["shared"][0]
        del pooled
    # Audit one removal by an independent rebuild from retained examples.
    del records
    records = {
        k: [(g.to(device), b.to(device)) for g, b in load(out / f"stats-{k}.pt")]
        for k in TASKS
    }
    removed = bank(records, arm, "B")
    fresh = {}
    for k in "ACDE":
        d, z, t = task_data(folder, meta, out, k, arm, text, False, device)
        y = d["y"].to(device).double()
        fresh[k] = [stats(z[t == i], y[t == i]) for i in range(len(records[k]))]
    oracle = bank(fresh, arm)
    if removed.keys() != oracle.keys():
        raise ValueError("Retained routes mismatch")
    errors = {}
    for key, w in removed.items():
        err = ((w - oracle[key]).norm() / oracle[key].norm().clamp_min(1e-12)).item()
        if not math.isfinite(err) or err > 1e-10:
            raise ArithmeticError(f"Deletion discrepancy {err}")
        errors[key] = err
    write(
        out / "audit.json",
        {"omitted": "B", "active": "ACDE", "relative_errors": errors},
    )
    scores, refs, controls = {}, {}, {}
    for k in TASKS:
        d, z, t = task_data(folder, meta, out, k, arm, text, True, device)
        pred = torch.empty_like(d["y"], device=device, dtype=torch.double)
        for i, w in enumerate(weights[k if arm == "X1" else "shared"]):
            pred[t == i] = z[t == i] @ w
        ref = score(d, torch.zeros_like(d["y"]))
        if arm in TIMED:
            controls[k] = score(d, (z @ control).cpu())
            refs[k] = ref
        elif not math.isclose(ref, baseline[k], rel_tol=1e-5):
            raise ValueError(f"Changed FT0 {k}")
        scores[k] = score(d, pred.cpu())
    scores["macro"] = sum(scores.values()) / len(TASKS)
    if arm in TIMED:
        for vals in (refs, controls):
            vals["macro"] = sum(vals.values()) / len(TASKS)
        report = {
            "historical": baseline,
            "fresh": refs,
            "shared": controls,
            "gain_vs_shared": controls["macro"] - scores["macro"],
        }
        write(out / "paired.json", report)
        print(
            "PAIRED", arm, refs["macro"], controls["macro"], scores["macro"], flush=True
        )
    write(out / "heldout.json", scores)
    print("HELDOUT", arm, scores, flush=True)


class Routed(Measured):
    def __init__(self, arm, weights, text, meta, out):
        self.arm, self.bank, self.text, self.folder = arm, weights, text, out
        super().__init__(
            lambda h: features(h, self.code),
            meta["horizon"],
            next(iter(weights.values()))[0],
            meta["model_horizon"],
        )

    def begin(self, noise, n):
        if n != 4:
            raise ValueError("Expected 4 sampler evaluations")
        super().begin(noise, n)
        self.route = None

    def prompt(self, text):
        if self.calls % 4:
            raise ValueError("Incomplete prior action chunk")
        self.route = (
            {instruction(k): k for k in TASKS}[text] if self.arm == "X1" else "shared"
        )
        self.code = self.text[text] if self.arm in LANG else None

    def __call__(self, module, args, out):
        self.w = self.bank[self.route][self.calls % 4 if self.arm in TIMED else 0]
        return super().__call__(module, args, out)


def evaluate(out, weights, meta, arm):
    from joint.frozen import replay

    def device(path):
        return {k: v.float().cuda() for k, v in load(path).items()}

    hook = Routed(
        arm,
        device(out / "fit.pt"),
        device(out / "codes.pt") if arm in LANG else {},
        meta,
        out,
    )
    for k in TASKS:
        for i in range(RESETS):
            if not (out / f"energy-{ord(k) * 100 + i}.json").exists():
                (out / "rollouts" / f"ft-{k}-{i:02}.json").unlink(missing_ok=True)
    replay(
        out,
        {"seed": 0, "manifest": meta},
        TASKS,
        weights,
        correction=hook,
        resets=RESETS,
        isolated=True,
    )
    hook.flush()
    summarize(out, RESETS, True)


def main(root, arm, phase):
    if arm not in ARMS or os.getenv("JOINT_ADAPTER"):
        raise ValueError("Invalid arm or unexpected adapter")
    weights, meta, _ = study(root.parent, "FT0")
    folder = weights.parent / "cache"
    if not matches(meta) or meta["seed"] != 0 or meta["batch"] != 2:
        raise ValueError("Unexpected cache")
    out = root / arm
    out.mkdir(parents=True, exist_ok=True)
    pin(
        out / "config.json",
        {
            "arm": arm,
            "revision": os.environ["X_REV"],
            "sha256": meta["ft_sha256"],
            "selection": meta["selection"],
            "lam": 1,
            "steps": 4,
            "resets": RESETS,
        },
    )
    if phase == "prepare":
        prepare(out, folder, meta, weights, arm)
    elif phase == "fit":
        fit(
            out,
            root / "timed" if arm in TIMED else folder,
            meta,
            arm,
            read(weights.parent / "baseline.json"),
        )
    elif phase == "eval":
        evaluate(out, weights, meta, arm)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
