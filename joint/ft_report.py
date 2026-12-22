"""Print paired held-out and rollout deltas without loading torch on login nodes."""
import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def report(root):
    baseline = read(root / "baseline.json")
    if not baseline:
        baseline = read(root / "target_heldout.json")
    scores = {"FT0": baseline["macro"]} if baseline else {}
    pairs = {}
    print(
        "Arm    Error   Gain vs FT0   Rollouts   Successes   Applied rho per flow step"
    )
    for name in ("FT0", "FT1", "FT2", "FT3", "FT4"):
        folder = root / name
        held = read(folder / "heldout.json")
        if held:
            scores[name] = held["macro"]["corrected"]
        r = read(folder / "results.json")
        if r:
            pairs[name] = {
                (v["task"], v["init_index"], v["noise"]): v
                for rows in r["tasks"].values()
                for v in rows
            }
        partial = [read(f) for f in (folder / "rollouts").glob("ft-*.json")]
        value = (
            f"{scores[name]:.5f} {scores['FT0']-scores[name]:+12.5f}"
            if name in scores
            else "pending".ljust(20)
        )
        print(
            name,
            value,
            f"{len(partial):5}/15",
            f"{sum(x['success'] for x in partial):9}",
            " ".join(f"{v:.4f}" for v in r.get("rho_by_flow_step", [])),
        )
    for left, right in [("FT2", "FT3"), ("FT2", "FT4"), ("FT3", "FT4"), ("FT1", "FT4")]:
        if left in scores and right in scores:
            print(
                f"Error reduction {left} -> {right}: {scores[left]-scores[right]:+.6f}"
            )
    for name, cur in pairs.items():
        if "FT0" not in pairs or name == "FT0":
            continue
        ref = pairs["FT0"]
        if cur.keys() != ref.keys() or len(cur) != 15:
            raise ValueError("Rollout pairing mismatch")
        wins = sum(cur[i]["success"] and not ref[i]["success"] for i in ref)
        losses = sum(ref[i]["success"] and not cur[i]["success"] for i in ref)
        steps = [
            ref[i]["steps"] - cur[i]["steps"]
            for i in ref
            if cur[i]["success"] and ref[i]["success"]
        ]
        print(
            name,
            "vs FT0 wins",
            wins,
            "losses",
            losses,
            "joint successes",
            len(steps),
            "mean steps saved",
            round(sum(steps) / len(steps), 2) if steps else "n/a",
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
