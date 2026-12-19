"""Require a complete matched evaluation grid before computing contrasts."""

import json
import statistics
import sys
from pathlib import Path


def report(root, resets):
    arms = {}
    for arm in ("E0", "E3", "E5", "E6"):
        out = root / arm
        scores = []
        for i, seen in enumerate(["ABC", "ABC", "ABCD", "ABCDE", "ABCDE"]):
            row = {}
            for k in seen:
                results = []
                for j in range(resets):
                    v = json.loads(
                        (out / "rollouts" / f"{i}-{k}-{j:02}.json").read_text()
                    )
                    if (v["checkpoint"], v["task"], v["init_index"]) != (i, k, j):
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
    return dict(arms=arms, E5_minus_control_drop=contrasts, resets=resets)


if __name__ == "__main__":
    for path in sys.argv[2:]:
        root = Path(path)
        result = report(root, int(sys.argv[1]))
        (root / "results.json").write_text(json.dumps(result, indent=2))
        print(root, result["E5_minus_control_drop"])
