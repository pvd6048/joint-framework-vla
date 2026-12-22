"""Conventional F–J training, frozen transfer and matched A–E residual fits."""
import os
import sys
from pathlib import Path

from joint import conventional as ft
from joint import ft_ridge as ridge
from joint.acquisition import pin, write
from joint.groot import cache, checkpoint_digest, signature
from joint.mathops import AUX
from joint.run import load


def make_plan(source, splits, revision, sig):
    ridge.validate(source, sig)
    if set(splits) != set(AUX):
        raise ValueError("Expected only F–J splits")
    for k, (train, practice, test) in splits.items():
        ids = train + practice + test
        if (
            not train
            or len(practice) < 2
            or len(test) != 2
            or len(ids) != len(set(ids))
        ):
            raise ValueError(f"Invalid auxiliary split {k}")
    selection = {k: splits[k][0] for k in AUX}
    selection["test"] = {k: splits[k][2] for k in AUX}
    recipe = {
        k: source[k] for k in ("steps", "batch", "micro", "lr", "wd", "warmup", "clip")
    }
    if recipe["batch"] % recipe["micro"]:
        raise ValueError("Invalid microbatch")
    return dict(
        **recipe,
        revision=revision,
        signature=sig,
        tasks=AUX,
        selection=selection,
        aux_splits=splits,
    )


def main(root, phase):
    from vlu.tasks import TASKS, GOAL_TASK_NAMES

    if os.getenv("JOINT_ADAPTER"):
        raise ValueError("Auxiliary conventional training requires original GR00T")
    TASKS.update(dict(zip(AUX, GOAL_TASK_NAMES[5:], strict=True)))
    runs = root.parent
    source = ridge.read(runs / f"compare-{ridge.SOURCE[:10]}" / "ft/plan.json")
    splits = ridge.read(runs / "aux-3b074e99b2/train/lora/splits.json")
    plan = make_plan(source, splits, os.environ["AFT_REV"], signature())
    pin(root / "plan.json", plan)
    weights = root / "weights.safetensors"
    if phase == "train":
        ft.train(root, plan, tasks=AUX)
        pin(root / "checkpoint.json", dict(sha256=checkpoint_digest(weights)))
        return
    digest = ridge.read(root / "checkpoint.json")["sha256"]
    if checkpoint_digest(weights) != digest:
        raise ValueError("Auxiliary checkpoint changed")
    folder = root / "cache"
    target = dict(source["selection"], splits=splits)
    pin(root / "target_split.json", target)
    if phase == "heldout":
        ft.heldout(root, plan, tasks=AUX, filename="aux_heldout.json")
    elif phase == "transfer":
        ft.heldout(root, dict(plan, selection=target), filename="target_heldout.json")
    elif phase == "cache":
        cache(folder, 0, 2, 0, selection=target, weights=weights)
        meta = load(folder / "manifest.pt")
        baseline = ridge.verify(
            folder, meta, ridge.read(root / "target_heldout.json"), weights
        )
        write(root / "baseline.json", baseline)
        print("TRANSFER PARITY", baseline)
    elif phase == "eval-FT0":
        ridge.evaluate(root / "FT0", weights, plan["signature"], "FT0")
    elif phase == "positive":
        from joint.frozen import replay

        out = root / "positive"
        out.mkdir(exist_ok=True)
        replay(
            out,
            dict(seed=0, manifest=plan["signature"]),
            AUX,
            weights,
            resets=ridge.RESETS,
            isolated=True,
        )
        ridge.summarize(out, ridge.RESETS, False, AUX, "aux")
    else:
        meta = load(folder / "manifest.pt")
        if meta["ft_sha256"] != digest or meta["selection"] != target:
            raise ValueError("Cache mismatch")
        action, arm = phase.split("-")
        if action == "fit" and arm in ridge.KINDS:
            ridge.fit(folder, root / arm, arm, meta, ridge.read(root / "baseline.json"))
        elif action == "eval" and arm in ridge.KINDS:
            ridge.evaluate(root / arm, weights, meta, arm)
        else:
            raise ValueError(phase)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
