"""Exercise the adapter-only policy via the normal simulator server on F–J."""

import json
import os
import sys
from pathlib import Path
from joint.acquisition import pin, write
from joint.groot import signature
from joint.mathops import AUX


def summarize(out, tasks):
    results = {}
    for k in tasks:
        row = json.loads((out / "rollouts" / f"aux-{k}-00.json").read_text())
        if (row["task"], row["checkpoint"], row["init_index"], row["noise"]) != (
            k,
            "aux",
            0,
            100 * ord(k),
        ) or type(row["success"]) is not bool:
            raise ValueError(k)
        results[k] = row["success"]
    return results


def choose(study, mode):
    for name in ("train", "extend"):
        folder = study / name
        record = json.loads((folder / "lora/validation.json").read_text())
        if mode == "extend" and name == "train":
            if record["passed"]:
                raise ValueError("Training already passed the validation gate")
            return folder / "lora"
        if record["passed"]:
            measured = summarize(folder / "positive", AUX)
            print(
                "Training-task successes",
                sum(measured.values()),
                "of 5",
                file=sys.stderr,
            )
            return folder / "lora/adapter.pt"
    raise ValueError(
        "Both validation budgets failed. Inspect validation and F–J rollouts before transfer."
    )


def run(root, smoke):
    from joint.frozen import replay
    from joint.run import load
    from joint.auxiliary import digest

    adapter = Path(os.environ["JOINT_ADAPTER"])
    plan = load(adapter)["plan"]
    if plan["revision"] != os.environ["AUX_REV"] or plan["tasks"] != AUX:
        raise ValueError("Unexpected adapter")
    tasks = "F" if smoke else AUX
    out = root / "positive"
    out.mkdir(exist_ok=True)
    pin(out / "policy.json", dict(tasks=tasks, adapter=digest(adapter)))
    meta = signature()
    replay(out, dict(seed=0, manifest=meta), tasks)
    results = summarize(out, tasks)
    write(out / "results.json", results)
    print("AUX ROLLOUTS", results)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "choose":
        print(choose(root, sys.argv[3]))
    else:
        run(root, sys.argv[2] == "smoke")
