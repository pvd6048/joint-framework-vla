"""One-factor decoder sweeps. Each Slurm group owns its result directory."""

import json
import math
import os
import sys
from argparse import Namespace
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.aux_study import heldout
from joint.auxiliary import digest
from joint.groot import matches
from joint.run import fit, load, save

GRIDS = {
    "Z": [
        (f"Z{i}", "P0", p, 1.0)
        for i, p in enumerate((64, 128, 256, 512, 1024, 2048), 1)
    ],
    "P": [(f"P{i}", f"P{i}", 256, 1.0) for i in range(6)],
    "R": [
        (f"R-{lam:g}", "P0", 256, lam)
        for lam in (1.0, 0.001, 0.01, 0.1, 10.0, 100.0, 1000.0)
    ],
}


def screen(base, root, spec, device="cuda", steps=1000):
    name, kind, p, lam = spec
    root = root / name
    root.mkdir(exist_ok=True, parents=True)
    fixed = name.startswith("R-") or name in ("Z3", "P0")
    meta = load(base / "manifest.pt")
    if meta.get("selection", {}).get("blocks") or meta["seed"] != 0:
        raise ValueError("Expected seed-zero decoder cache")
    meta.update(projector=kind, fixed_h0=fixed)
    source = base / "E5/projection.pt"
    if fixed:
        meta["h0_digest"] = digest(source)
    count = 0 if fixed or kind in ("P5", "raw", "random") else steps
    pin(root / "inputs.json", {"meta": meta, "p": p, "lambda": lam, "steps": count})
    if fixed:
        save(load(source), root / "initial.pt")
    save(meta, root / "manifest.pt")
    for k in [*"ABCDEFGHIJ", *(f"held-{s}" for s in "ABCDE")]:
        src = base / f"{k}.pt"
        dst = root / src.name
        if not dst.exists():
            dst.symlink_to(src.resolve(strict=True))
        elif not dst.samefile(src):
            raise ValueError(f"Unexpected cache file {dst}")
    cfg = Namespace(
        root=root,
        device=device,
        seed=0,
        p=p,
        lam=lam,
        lr=0.0003,
        beta=0.1,
        rows=256,
        steps=count,
    )
    fit(cfg, "E5")
    heldout(root, "E5")
    out = root / "E5"
    scores = json.loads((out / "heldout.json").read_text())
    ref = json.loads((base / "E5/heldout.json").read_text())
    for k in "ABCDE":
        for metric in ("no_ridge", "ridge"):
            value = scores[k][metric]
            check = metric == "no_ridge" or (fixed and lam == 1)
            if not math.isfinite(value) or (
                check and abs(value - ref[k][metric]) > 1e-5
            ):
                raise ValueError(f"{name} {k} {metric} invalid or mismatched: {value}")
    audit = json.loads((out / "audit.json").read_text())
    result = {
        "name": name,
        "projection": kind,
        "p": p,
        "lambda": lam,
        "updates": count,
        "macro": scores["macro"]["ridge"],
        "delta_h0": scores["macro"]["ridge"] - ref["macro"]["ridge"],
        "max_condition": max(a["condition"] for a in audit),
        "max_relative_error": max(a["relative_error"] for a in audit),
    }
    write(root / "summary.json", result)
    print("RESULT", result, flush=True)
    return result


def main(runs, group, rev):
    root = runs / f"sweeps-{rev[:10]}"
    base = runs / "aux-3b074e99b2/adapted"
    if not matches(load(base / "manifest.pt")):
        raise ValueError("Model, adapter or dataset changed")
    specs = sorted(GRIDS[group], key=lambda x: x[0] not in ("Z3", "P0", "R-1"))
    results = []
    failures = []
    for spec in specs:
        print("START", spec, flush=True)
        try:
            results.append(screen(base, root, spec))
        except (
            ArithmeticError,
            torch.linalg.LinAlgError,
            torch.cuda.OutOfMemoryError,
        ) as exc:
            failures.append([spec[0], str(exc)])
            write(root / f"{group}-failures.json", failures)
            print("REJECTED", failures[-1], flush=True)
            if spec == specs[0]:
                raise
        torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(f"Rejected arms: {failures}")
    (root / f"{group}-failures.json").unlink(missing_ok=True)
    write(root / f"{group}.json", sorted(results, key=lambda x: x["macro"]))
    print("COMPLETE", group)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], os.environ["SWEEP_REV"])
