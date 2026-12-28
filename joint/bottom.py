"""Auxiliary F–K training, no target examples until the frozen transfer study."""

import os
import sys
from pathlib import Path

from joint import conventional as ft
from joint import extended, x5_checks, xstudy
from joint.acquisition import pin, write
from joint.aux_conventional import make_plan
from joint.auxiliary import divide
from joint.bottom_data import IDS, REV, TEXT, digest, paths
from joint.ft_ridge import read, summarize
from joint.groot import cache, checkpoint_digest, signature
from joint.mathops import AUX
from joint.run import load
from vlu.tasks import GOAL_TASK_NAMES, TASKS

GROUP = AUX + "K"


def extend(plan):
    if plan["tasks"] != AUX or set(plan["aux_splits"]) != set(AUX):
        raise ValueError("Only F-J can precede K")
    split = list(divide([(i, 0) for i in range(len(IDS))]))
    plan["tasks"] = GROUP
    plan["aux_splits"]["K"] = split
    plan["selection"]["K"] = split[0]
    plan["selection"]["test"]["K"] = split[2]
    if set(plan["selection"]) != set(GROUP) | {"test"} or set(
        plan["selection"]["test"]
    ) != set(GROUP):
        raise ValueError("Target in auxiliary selection")
    return plan


def main(root, phase):
    from joint.frozen import replay

    if os.getenv("JOINT_ADAPTER"):
        raise ValueError("Unexpected adapter")
    runs = root.parent
    data = Path(os.environ["K_DATA"])
    rec = read(data / "ready.json")
    if (
        rec["revision"] != REV
        or rec["ids"] != IDS
        or not set(paths()) <= rec["sha256"].keys()
    ):
        raise ValueError("Check K data provenance")
    TASKS.update(zip(AUX, GOAL_TASK_NAMES[5:], strict=True))
    TASKS["K"] = TEXT.replace(" ", "_")
    source = read(runs / "compare-07e1fe6531/ft/plan.json")
    splits = read(runs / "aux-3b074e99b2/train/lora/splits.json")
    plan = extend(make_plan(source, splits, os.environ["BOTTOM_REV"], signature()))
    plan["data_k"] = digest(data / "ready.json")
    pin(root / "plan.json", plan)
    weights = root / "weights.safetensors"
    if phase == "train":
        for path, expected in rec["sha256"].items():
            if digest(data / path) != expected:
                raise ValueError(path)
        print("AUX TRAIN", GROUP, plan["steps"], TEXT)
        ft.train(root, plan, tasks=GROUP, medium=True)
        pin(root / "checkpoint.json", {"sha256": checkpoint_digest(weights)})
        return
    sha = read(root / "checkpoint.json")["sha256"]
    if checkpoint_digest(weights) != sha:
        raise ValueError("Weights changed")
    if phase == "aux":
        ft.heldout(root, plan, tasks=AUX, filename="aux.json")
        ft.heldout(root, plan, tasks="K", filename="K.json")
        return
    if phase in ("K", "FT0", "positive"):
        group, n, start = {
            "K": ("K", 10, 0),
            "FT0": (ft.TASKS, 10, 3),
            "positive": (AUX, 3, 0),
        }[phase]
        out = root / phase
        out.mkdir(exist_ok=True)
        os.environ["JOINT_RESET_START"] = str(start)
        replay(
            out,
            {"seed": 0, "manifest": plan["signature"]},
            group,
            weights,
            resets=n,
            isolated=group != "K",
        )
        summarize(out, n, False, group, "ft" if phase == "FT0" else "aux", start)
        return
    target = dict(source["selection"], splits={k: splits[k] for k in AUX})
    pin(root / "target_split.json", target)
    folder = root / "cache"
    out = root / "X5"
    out.mkdir(exist_ok=True)
    if phase == "cache":
        cache(folder, 0, 2, 0, selection=target, weights=weights)
        return
    meta = load(folder / "manifest.pt")
    if meta["selection"] != target or meta["ft_sha256"] != sha:
        raise ValueError("Cross-checkpoint cache")
    if phase == "timed":
        xstudy.prepare(out, folder, meta, weights, "X5")
    elif phase == "fit":
        extended.prepare(out, root / "timed", meta)
        import torch

        from joint.ft_ridge import rows, score

        refs = {}
        for k in ft.TASKS:
            d = rows(folder, meta, k, True)
            refs[k] = score(d, torch.zeros_like(d["y"]))
        refs["macro"] = sum(refs.values()) / 5
        write(root / "target.json", refs)
        xstudy.fit(out, root / "timed", meta, "X5", refs)
    elif phase == "eval":
        x5_checks.evaluate(out, out, out / "fit.pt", weights, meta, False)
        after = x5_checks.baseline(out)
        original = x5_checks.baseline(runs / "extended-0108b8fbab/X5")
        zero = x5_checks.baseline(root / "FT0")
        report = {
            "vs_previous": x5_checks.compare(original, after),
            "vs_zero": x5_checks.compare(zero, after),
        }
        write(root / "comparison.json", report)
        print("MATCHED", report)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
