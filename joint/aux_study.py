"""Matched downstream acquisition, deletion and evaluation experiment."""

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import torch

from joint.acquisition import STAGES, pin, write
from joint.groot import cache, matches, signature
from joint.heads import build
from joint.mathops import STREAM, mse
from joint.run import fit, load


def selection(previous, smoke):
    chosen = {"practice_frames": 16 if smoke else 256, "test": {}}
    for k in STAGES:
        ids = json.loads((previous / f"{k}.json").read_text())
        train = ids["train"]
        if len(set(train)) != 20 or len(train) != 20 or set(train) & set(ids["test"]):
            raise ValueError(f"Invalid {k} split")
        if len(ids["test"]) != 4 or len(set(ids["test"])) != 4:
            raise ValueError("Expected four evaluation demos")
        chosen[k] = train[:1] if smoke else train
        chosen["test"][k] = ids["test"][:1] if smoke else ids["test"]
    return chosen


@torch.no_grad()
def heldout(root, arm):
    out = root / arm
    cfg = json.loads((out / "config.json").read_text())
    net = build(cfg["manifest"], cfg["p"])
    net.load_state_dict(load(out / "projection.pt"))
    net.eval()
    results = {}
    for k, (index, _) in STAGES.items():
        d = load(root / f"held-{k}.pt")
        w = load(out / f"head{index}.pt")["w"]
        y = d["y"].double()
        pred = torch.cat([net(h.float()).double() @ w for h in d["h"].split(2048)])
        scores = {}
        for name, x in (("no_ridge", torch.zeros_like(y)), ("ridge", pred)):
            scores[name] = sum(
                mse(x[d["demo"] == j], y[d["demo"] == j]).item()
                for j in d["demo"].unique()
            ) / len(d["demo"].unique())
        results[k] = scores
        print("HELDOUT", k, scores)
    results["macro"] = {
        name: sum(r[name] for r in results.values()) / len(results) for name in scores
    }
    print("HELDOUT macro", results["macro"])
    write(out / "heldout.json", results)


def report(root, arms):
    result = {}
    for arm in arms:
        scores = []
        for i, (_, seen) in enumerate(STREAM):
            row = {}
            for k in seen:
                f = root / arm / "rollouts" / f"{i}-{k}-00.json"
                r = json.loads(f.read_text())
                if (r["task"], r["checkpoint"], r["init_index"], r["noise"]) != (
                    k,
                    i,
                    0,
                    100 * ord(k),
                ) or type(r["success"]) is not bool:
                    raise ValueError(f)
                row[k] = int(r["success"])
            scores.append(row)
        result[arm] = dict(
            acquisition={k: scores[i][k] for k, (i, _) in STAGES.items()}, stream=scores
        )
    write(root / "results.json", result)
    print("BEHAVIOR", result)


def main(root, previous, phase, smoke, multi=False):
    arm = "E5"
    root.mkdir(exist_ok=True, parents=True)
    ids = selection(previous, smoke)
    if multi:
        from joint.fusion import BLOCKS

        ids["blocks"] = list(BLOCKS)
    if os.getenv("JOINT_ADAPTER"):
        folder = Path(os.environ["JOINT_ADAPTER"]).parent
        ids["splits"] = json.loads((folder / "splits.json").read_text())
    pin(
        root / "study.json",
        dict(
            selection=ids,
            signature=signature(),
            revision=os.environ["AUX_REV"],
            smoke=smoke,
        ),
    )
    if phase == "cache":
        cache(root, 0, 2, 0, selection=ids)
    elif phase == "fit":
        meta = load(root / "manifest.pt")
        if not matches(meta) or meta["selection"] != ids:
            raise ValueError("Wrong cache")
        cfg = Namespace(
            root=root,
            device="cuda",
            seed=0,
            p=256,
            lam=1.0,
            lr=0.0003,
            beta=0.1,
            rows=256,
            steps=5 if smoke else 1000,
        )
        fit(cfg, arm)
        heldout(root, arm)
    elif phase == "eval":
        from joint.evaluate import evaluate

        evaluate(root / arm, 1)
    elif phase == "baseline":
        from joint.frozen import run

        run(root / arm, root / "adapter_only", False)
    elif phase == "report":
        report(
            root,
            ["E5", "adapter_only"]
            if os.getenv("JOINT_ADAPTER") and not multi
            else ["E5"],
        )
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        sys.argv[4] == "smoke",
        sys.argv[4] == "multi",
    )
