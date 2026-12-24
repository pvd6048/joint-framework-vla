"""Post-FT residual diagnostics. No deletion claim for a target-trained base."""

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from joint.acquisition import pin, write
from joint.conventional import TASKS
from joint.groot import Correction, action_slice, cache, checkpoint_digest, signature
from joint.mathops import mse, solve, stats
from joint.projectors import projector
from joint.run import load, practice, save

SOURCE = "07e1fe6531646350a4ecb7c7944bd668a5b7f2d9"
KINDS = {"FT1": "raw", "FT2": "random", "FT3": "P1", "FT4": "P0"}
RESETS = 3


def read(path):
    return json.loads(path.read_text())


def validate(plan, sig):
    if plan["revision"] != SOURCE or plan["steps"] != 10000 or plan["signature"] != sig:
        raise ValueError("Expected the original 10k FT plan and identical data")
    split = plan["selection"]
    if split.get("blocks") or split["practice_frames"] != 256:
        raise ValueError("Expected decoder features and 256 practice frames")
    for k in TASKS:
        train, test = split[k], split["test"][k]
        if len(train) != 20 or len(test) != 4 or len(set(train + test)) != 24:
            raise ValueError(f"Invalid FT split {k}")


def rows(folder, meta, k, test=False):
    data = load(folder / (f"held-{k}.pt" if test else f"{k}.pt"))
    split = meta["selection"]
    ids = split["test"][k] if test else split[k]
    if set(data["demo"].unique().tolist()) != set(ids):
        raise ValueError(f"Cache split mismatch {k}")
    return data


def score(d, prediction):
    by_demo = {}
    for j in d["demo"].unique().tolist():
        ix = d["demo"] == j
        by_demo[j] = mse(prediction[ix], d["y"][ix].double()).item()
    return sum(by_demo.values()) / len(by_demo)


def verify(folder, meta, reference, weights=None):
    baseline = {}
    for k in TASKS:
        d = rows(folder, meta, k, True)
        baseline[k] = score(d, torch.zeros_like(d["y"]))
    baseline["macro"] = sum(baseline.values()) / len(TASKS)
    if weights is not None:
        from joint.ft_parity import audit

        audit(folder, meta, reference, weights, baseline)
        return baseline
    for k, value in baseline.items():
        if not math.isclose(value, reference[k], abs_tol=1e-5, rel_tol=1e-4):
            raise ValueError(f"FT0 mismatch {k}: {value} vs {reference[k]}")
    return baseline


def fit(folder, out, arm, meta, baseline, device="cuda", width=512, steps=1000):
    torch.manual_seed(0)
    kind = KINDS[arm]
    p = meta["width"] if arm == "FT1" else width
    net = projector(kind, meta["width"], p).to(device)
    updates = steps if arm in ("FT3", "FT4") else 0
    cfg = SimpleNamespace(seed=0, rows=256, lr=3e-4, lam=1.0, beta=0.1, steps=updates)
    out.mkdir(exist_ok=True, parents=True)
    pin(
        out / "config.json",
        dict(arm=arm, kind=kind, p=p, **vars(cfg), sha256=meta["ft_sha256"]),
    )
    if updates:
        practice(folder, out, "E5", net, cfg, device)
    net.eval().requires_grad_(False)

    # One joint solve on all five targets, excluding every evaluation demo.
    s = torch.zeros(p, p, dtype=torch.float64, device=device)
    t = s.new_zeros((p, meta["dims"]))
    for k in TASKS:
        data = rows(folder, meta, k)
        for h, y in zip(data["h"].split(4096), data["y"].split(4096), strict=True):
            a, b = stats(net(h.to(device).float()).double(), y.to(device).double())
            s += a
            t += b
    w = solve(s, t, cfg.lam)
    err = ((s @ w + cfg.lam * w - t).norm() / t.norm().clamp_min(1e-12)).item()
    if not math.isfinite(err) or err > 1e-7:
        raise ArithmeticError(f"Ridge normal equation residual {err}")
    save(dict(projection=net.state_dict(), w=w, kind=kind, p=p), out / "fit.pt")
    scores = {}
    for k in TASKS:
        d = rows(folder, meta, k, True)
        pred = torch.cat(
            [(net(h.to(device).float()).double() @ w).cpu() for h in d["h"].split(4096)]
        )
        scores[k] = score(d, pred)
    scores["macro"] = sum(scores.values()) / len(TASKS)
    result = {
        k: dict(
            ft0=baseline[k],
            corrected=v,
            gain=baseline[k] - v,
            gain_pct=100 * (baseline[k] - v) / baseline[k],
        )
        for k, v in scores.items()
    }
    write(out / "heldout.json", result)
    print("HELDOUT", arm, result["macro"], "solve residual", err)


class Measured(Correction):
    """Accumulate applied, dtype-rounded delta and base energy per flow step."""

    def begin(self, noise, n):
        self.flush()
        self.noise = noise
        self.calls = 0
        self.energy = torch.zeros(n, 2, device=self.w.device, dtype=torch.float64)

    @torch.no_grad()
    def __call__(self, module, args, out):
        step = self.calls % len(self.energy)
        updated = super().__call__(module, args, out)
        real = action_slice(out.shape[1], self.total, self.horizon)
        v = out[:, real, : self.w.shape[1]].float()
        dv = updated[:, real, : self.w.shape[1]].float() - v
        self.energy[step] += torch.stack([dv.square().sum(), v.square().sum()])
        return updated

    def flush(self):
        if not hasattr(self, "energy"):
            return
        if not self.calls or self.calls % len(self.energy):
            raise ValueError("Incomplete flow integration")
        write(self.folder / f"energy-{self.noise}.json", self.energy.tolist())
        del self.energy


def summarize(out, resets, corrected, group=TASKS, label="ft", start=0):
    tasks = {}
    total = None
    for k in group:
        tasks[k] = []
        for i in range(start, start + resets):
            noise = ord(k) * 100 + i
            r = read(out / "rollouts" / f"{label}-{k}-{i:02}.json")
            if (r["task"], r["checkpoint"], r["init_index"], r["noise"]) != (
                k,
                label,
                i,
                noise,
            ) or type(r["success"]) is not bool:
                raise ValueError(f"Unmatched rollout {k} {i}")
            tasks[k].append(r)
            if corrected:
                energy = torch.tensor(
                    read(out / f"energy-{noise}.json"), dtype=torch.double
                )
                total = energy if total is None else total + energy
    records = [r for group in tasks.values() for r in group]
    result = dict(
        successes=sum(r["success"] for r in records), trials=len(records), tasks=tasks
    )
    if corrected:
        result["rho_by_flow_step"] = (
            (total[:, 0] / total[:, 1].clamp_min(1e-24)).sqrt().tolist()
        )
    write(out / "results.json", result)
    print("BEHAVIOR", out.name, result["successes"], "/", len(records))


def evaluate(out, weights, meta, arm):
    from joint.frozen import replay

    out.mkdir(exist_ok=True, parents=True)
    hook = None
    if arm != "FT0":
        record = load(out / "fit.pt")
        net = projector(record["kind"], meta["width"], record["p"])
        net.load_state_dict(record["projection"])
        hook = Measured(
            net.eval().cuda(),
            meta["horizon"],
            record["w"].float().cuda(),
            meta["model_horizon"],
        )
        hook.folder = out
        # A crash can leave a rollout without its final energy record. Recompute it.
        for k in TASKS:
            for i in range(RESETS):
                if not (out / f"energy-{ord(k) * 100 + i}.json").exists():
                    (out / "rollouts" / f"ft-{k}-{i:02}.json").unlink(missing_ok=True)
    replay(
        out,
        dict(seed=0, manifest=meta),
        TASKS,
        weights,
        correction=hook,
        resets=RESETS,
        isolated=True,
    )
    if hook:
        hook.flush()
    summarize(out, RESETS, hook is not None)


def main(root, phase, arm):
    if os.getenv("JOINT_ADAPTER"):
        raise ValueError("No LoRA in FT comparison")
    src = root.parent / f"compare-{SOURCE[:10]}" / "ft"
    folder = root / "cache"
    weights = src / "weights.safetensors"
    plan = read(src / "plan.json")
    validate(plan, signature())
    ref = read(src / "heldout.json")
    if phase == "cache":
        old = root.parent / "ft-ridge-6d4a8583ac" / "cache"
        if not folder.exists() and (old / "manifest.pt").is_file():
            folder.symlink_to(old, target_is_directory=True)
            print("Reusing original cache read-only", old)
        if not folder.is_symlink():
            cache(folder, 0, 2, 0, selection=plan["selection"], weights=weights)
        elif not folder.samefile(old):
            raise ValueError("Unexpected cache link")
    meta = load(folder / "manifest.pt")
    if (
        meta["ft_sha256"] != checkpoint_digest(weights)
        or meta["selection"] != plan["selection"]
        or meta["seed"] != 0
        or meta["batch"] != 2
    ):
        raise ValueError("FT cache provenance mismatch")
    if phase == "cache":
        baseline = verify(folder, meta, ref, weights)
        write(root / "baseline.json", baseline)
        print("FT0 PARITY", baseline)
    elif phase == "fit":
        fit(folder, root / arm, arm, meta, read(root / "baseline.json"))
    elif phase == "eval" and arm in ("FT0", *KINDS):
        evaluate(root / arm, weights, meta, arm)
    else:
        raise ValueError((phase, arm))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
