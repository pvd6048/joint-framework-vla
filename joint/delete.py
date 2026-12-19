"""Create a deployable retained head from saved active records, without demonstrations."""

import argparse
import json
from pathlib import Path

import torch

from joint.mathops import Ledger, solve
from joint.run import load, save


def export(source, destination, remove):
    cfg = json.loads((source / "config.json").read_text())
    records = load(source / "active_records.pt")
    if not remove or not set(remove) <= set(records):
        raise ValueError(f"Choose active goals from {sorted(records)}")
    ledger = Ledger()
    for k, record in records.items():
        ledger.add(k, record)
    for k in remove:
        ledger.remove(k)
    w = solve(ledger.s, ledger.t, cfg["lam"])
    if not torch.isfinite(w).all():
        raise ArithmeticError("Non-finite weights")
    destination.mkdir(parents=True, exist_ok=False)
    save(dict(w=w, active="".join(sorted(ledger.records))), destination / "head.pt")
    save(ledger.records, destination / "active_records.pt")
    save(load(source / "projection.pt"), destination / "projection.pt")
    (destination / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("remove")
    export(**vars(p.parse_args()))
