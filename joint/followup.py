"""Linear controls, saved-head rollouts and single demonstration diagnostic."""

import json
import sys
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.aux_study import report
from joint.auxiliary import digest
from joint.groot import matches
from joint.run import load
from joint.sweeps import screen


def grid(width):
    return [
        (f"L{i}", "P1", p, 1.0) for i, p in enumerate((128, 256, 512, 1024, 2048), 1)
    ] + [("L6", "raw", width, 1.0), ("L7", "random", 256, 1.0)]


def linear(base, root):
    meta = load(base / "manifest.pt")
    if not matches(meta):
        raise ValueError("Decoder cache mismatch")
    results = []
    failed = []
    for spec in grid(meta["width"]):
        print("START", spec, flush=True)
        try:
            results.append(screen(base, root, spec))
        except (
            ArithmeticError,
            torch.linalg.LinAlgError,
            torch.cuda.OutOfMemoryError,
        ) as exc:
            failed.append([spec[0], str(exc)])
            print("REJECTED", failed[-1], flush=True)
            write(root / "failures.json", failed)
        torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(failed)
    (root / "failures.json").unlink(missing_ok=True)
    write(root / "results.json", sorted(results, key=lambda r: r["macro"]))


def source(runs, name):
    path = runs / "sweeps-b80cc001ae" / name / "E5"
    cfg = json.loads((path / "config.json").read_text())
    expected = {"Z5": ("P0", 1024), "P1": ("P1", 256)}[name]
    meta = cfg["manifest"]
    if (
        (meta["projector"], cfg["p"]) != expected
        or not matches(meta)
        or cfg["seed"] != 0
        or cfg["lam"] != 1
        or not (path / "DONE").exists()
    ):
        raise ValueError(f"Wrong saved model {name}")
    return path, cfg


def behavior(runs, root, name):
    from joint.evaluate import evaluate

    path, cfg = source(runs, name)
    dst = root / name
    dst.mkdir(exist_ok=True)
    pin(
        dst / "source.json",
        {
            "config": cfg,
            "hashes": {
                f: digest(path / f)
                for f in ["projection.pt", *(f"head{i}.pt" for i in range(5))]
            },
        },
    )
    evaluate(path, 1, destination=dst)
    if name == "P1":
        report(root, ["Z5", "P1"])


if __name__ == "__main__":
    runs, root = map(Path, sys.argv[1:3])
    mode = sys.argv[3]
    if mode == "linear":
        linear(runs / "aux-3b074e99b2/adapted", root)
    elif mode == "demo":
        from joint.one_demo import run

        run(runs, root)
    else:
        behavior(runs, root, mode)
