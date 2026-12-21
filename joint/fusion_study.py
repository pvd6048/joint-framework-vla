"""Offline H2/H3/H5 screen using the existing, paired H0 and H1 captures."""

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.aux_study import heldout
from joint.auxiliary import digest
from joint.fusion import BLOCKS
from joint.groot import matches
from joint.run import fit, load, save

ARMS = {"H2": ["H2"], "H3": ["H3"], "H5": [f"H5-{b}" for b in BLOCKS]}


def layout(base, multi):
    expected = {
        **base,
        "selection": {**base["selection"], "blocks": list(BLOCKS)},
        "width": multi["width"],
    }
    d = base["width"]
    w, r = divmod(multi["width"] - d, len(BLOCKS))
    if expected != multi or r or w <= 0 or base["seed"] != 0:
        raise ValueError("H0/H1 cache contract or layout mismatch")
    return [w] * len(BLOCKS) + [d]


def combine(data, raw, d):
    for key in ("frames", "demo", "y"):
        if not torch.equal(data[key], raw[key]):
            raise ValueError(f"H3 unmatched {key}")
    x = raw["h"]
    if x.shape != data["h"][:, -d:].shape or x.dtype != data["h"].dtype:
        raise ValueError("H3 decoder shape/dtype mismatch")
    # Only the in-memory copy is changed. Keep unnormalized H0 input.
    data["h"][:, -d:] = x
    return data


def screen(root, base, multi, name, device="cuda", steps=1000, p=256):
    root.mkdir(parents=True, exist_ok=True)
    raw = load(base / "manifest.pt")
    meta = load(multi / "manifest.pt")
    widths = layout(raw, meta)
    meta.update(fusion_arm=name, widths=widths)
    if name == "H3":
        source = base / "E5/projection.pt"
        meta["initial_sha256"] = digest(source)
    pin(root / "inputs.json", meta)
    if name == "H3":
        save(load(source), root / "initial.pt")
    save(meta, root / "manifest.pt")
    for k in [*"ABCDEFGHIJ", *(f"held-{s}" for s in "ABCDE")]:
        src = multi / f"{k}.pt"
        dst = root / src.name
        if name == "H3":
            if dst.is_symlink():
                raise ValueError("Expected independent H3 cache")
            if not dst.exists():
                save(combine(load(src), load(base / src.name), widths[-1]), dst)
        elif not dst.exists():
            dst.symlink_to(src.resolve(strict=True))
        elif not dst.samefile(src):
            raise ValueError("Unexpected cache link")
    cfg = Namespace(
        root=root,
        device=device,
        seed=0,
        p=p,
        lam=1.0,
        lr=0.0003,
        beta=0.1,
        rows=256,
        steps=steps,
    )
    fit(cfg, "E5")
    heldout(root, "E5")
    out = root / "E5"
    scores = json.loads((out / "heldout.json").read_text())
    if (multi / "E5/heldout.json").exists():
        reference = json.loads((multi / "E5/heldout.json").read_text())
        for k in "ABCDE":
            if abs(scores[k]["no_ridge"] - reference[k]["no_ridge"]) > 1e-7:
                raise ValueError(f"Unmatched baseline for {k}")
    result = {
        "arm": name,
        "macro": scores["macro"],
        "max_relative_error": max(
            v["relative_error"] for v in json.loads((out / "audit.json").read_text())
        ),
    }
    state = load(out / "projection.pt")
    if name == "H2":
        result["weights"] = dict(
            zip([*map(str, BLOCKS), "decoder"], state["logits"].softmax(0).tolist())
        )
    if name == "H3":
        result["gate_weight_norm"] = state["gates.weight"].norm(dim=1).tolist()
    print("RESULT", result, flush=True)
    write(root / "summary.json", result)


def main(runs, group, revision):
    base = runs / "aux-3b074e99b2/adapted"
    multi = runs / "compare-07e1fe6531/multi"
    root = runs / f"fusion-{revision[:10]}"
    if not matches(load(multi / "manifest.pt")):
        raise ValueError("Model, data or adapter changed")
    for name in ARMS[group]:
        print("SCREEN", name, revision, flush=True)
        screen(root / name, base, multi, name)
    write(
        root / f"{group}.json",
        [json.loads((root / n / "summary.json").read_text()) for n in ARMS[group]],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], os.environ["FUSION_REV"])
