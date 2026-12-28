"""Read only, standard library dashboard."""

import json
import sys
from pathlib import Path


def report(root):
    for arm in ["E1", "E2", "E5"]:
        folder = root / arm
        logs = sorted(root.glob(arm + "-*.log"), key=lambda p: p.stat().st_mtime)
        done = (folder / "complete.json").exists()
        print(arm, "complete" if done else "pending / running")
        if logs and not done:
            print(
                logs[-1].read_text(errors="replace")[-400:].strip().split("\n")[-1][:95]
            )
        if arm == "E1":
            if done:
                print((folder / "complete.json").read_text())
            continue
        if arm == "E5" and (folder / "matrix.json").exists():
            m = json.loads((folder / "matrix.json").read_text())
            print(
                "Max audit",
                max(m["audit"].values()),
                "  Contribution columns A B C D E",
            )
            for k, v in m["contribution"].items():
                print(k, *[f"{v[t]:.4g}" for t in "ABCDE"])
        print("Condition     A      B      C      D      E")
        for sub in sorted(folder.glob("*/rollouts")):
            data = [json.loads(p.read_text()) for p in sub.glob("ft-*.json")]
            cells = []
            for k in "ABCDE":
                group = [r["success"] for r in data if r["task"] == k]
                cells.append(f"{sum(group)}/{len(group)}" if group else "-")
            print(f"{sub.parent.name:10}", *(v.rjust(6) for v in cells))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
