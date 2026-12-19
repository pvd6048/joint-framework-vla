"""Require a complete matched evaluation grid before computing contrasts."""

import json
import statistics
import sys
from pathlib import Path


def report(root, resets):
    arms = {}
    revised = (
        (root / "E5C").exists()
        or (root.parent / "plan").exists()
        and "study=1" in (root.parent / "plan").read_text()
    )
    methods = ["E0", "E3", "E5", "E6"]
    if revised:
        methods.extend(["E5C", "E5W", "E6C", "B1"])
    for arm in methods:
        out = root / ("E5C" if arm == "B1" else arm)
        scores = []
        for i, seen in enumerate(["ABC", "ABC", "ABCD", "ABCDE", "ABCDE"]):
            row = {}
            for k in seen:
                index = f"B1{i}-{k}" if arm == "B1" else i
                results = []
                for j in range(resets):
                    v = json.loads(
                        (out / "rollouts" / f"{index}-{k}-{j:02}.json").read_text()
                    )
                    if (v["checkpoint"], v["task"], v["init_index"]) != (index, k, j):
                        raise ValueError("Mislabelled rollout")
                    results.append(v["success"])
                row[k] = statistics.mean(results)
            scores.append(row)
        damage = {}
        for i, retained, removed in [(1, "AC", "B"), (4, "ACD", "E")]:
            drops = {k: scores[i - 1][k] - scores[i][k] for k in retained}
            damage[removed] = dict(
                mean=statistics.mean(drops.values()),
                worst=max(drops.values()),
                per_task=drops,
                removed_success=scores[i][removed],
            )
        arms[arm] = dict(
            success=scores,
            damage=damage,
            transfer_on_AC_after_D=statistics.mean(
                scores[2][k] - scores[1][k] for k in "AC"
            ),
            B_rebound=scores[-1]["B"] - scores[1]["B"],
        )
    contrasts = {
        a: {
            k: arms["E5"]["damage"][k]["mean"] - arms[a]["damage"][k]["mean"]
            for k in "BE"
        }
        for a in ("E0", "E3", "E6")
    }
    result = dict(arms=arms, E5_minus_control_drop=contrasts, resets=resets)
    if revised:
        result["E5C_minus_control_drop"] = {
            a: {
                k: arms["E5C"]["damage"][k]["mean"] - arms[a]["damage"][k]["mean"]
                for k in "BE"
            }
            for a in methods
            if a != "E5C"
        }
        result["diagnostics"] = {
            arm: json.loads((root / arm / "transfer.json").read_text())["diagnostics"]
            for arm in methods
            if arm != "B1"
        }
        result["transfer"] = {}
        out = root / "E5C"
        splits = json.loads((out / "transfer.json").read_text())["splits"]
        for task, stage in [("D", 2), ("E", 3)]:
            curve = {}
            for n in (0, 1, 5, 10, 20, "all"):
                if n != "all" and n > len(splits[task]["train"]):
                    continue
                labels = (
                    [stage, f"B1{stage}-{task}"]
                    if n == "all"
                    else [f"{side}{n}-{task}" for side in ("shared", "solo")]
                )
                values = []
                for j in range(resets):
                    pair = [
                        json.loads(
                            (
                                out / "rollouts" / f"{label}-{task}-{j:02}.json"
                            ).read_text()
                        )
                        for label in labels
                    ]
                    if pair[0]["noise"] != pair[1]["noise"] or any(
                        (v["task"], v["init_index"], v["checkpoint"])
                        != (task, j, label)
                        for v, label in zip(pair, labels)
                    ):
                        raise ValueError("Unmatched transfer pair")
                    values.append([int(v["success"]) for v in pair])
                curve[str(n)] = dict(
                    shared=statistics.mean(a for a, b in values),
                    isolated=statistics.mean(b for a, b in values),
                    gain=statistics.mean(a - b for a, b in values),
                    wins=sum(a > b for a, b in values),
                    losses=sum(a < b for a, b in values),
                )
            result["transfer"][task] = curve
    return result


if __name__ == "__main__":
    for path in sys.argv[2:]:
        root = Path(path)
        result = report(root, int(sys.argv[1]))
        (root / "results.json").write_text(json.dumps(result, indent=2))
        print(root, result["E5_minus_control_drop"])
