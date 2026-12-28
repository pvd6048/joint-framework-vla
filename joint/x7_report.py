"""Login-node dashboard, no torch required."""

import json
import sys
from pathlib import Path


def report(root):
    print("Demos   Error     A     B     C     D     E   Wins/done  Status")
    for n in (1, 2, 5, 10, 20):
        out = root / f"n{n}"
        path = out / "heldout.json"
        error = (
            f"{json.loads(path.read_text())['macro']:.5f}"
            if path.exists()
            else "pending"
        )
        counts = []
        for task in "ABCDE":
            wins = []
            for i in range(3, 13):
                f = out / "rollouts" / f"ft-{task}-{i:02}.json"
                if f.exists():
                    try:
                        wins.append(json.loads(f.read_text())["success"])
                    except json.JSONDecodeError:
                        continue
            counts.append((sum(wins), len(wins)))
        cells = " ".join(f"{a}/{b}".rjust(5) for a, b in counts)
        total = "/".join(str(sum(col)) for col in zip(*counts))
        status = "complete" if (out / "paired.json").exists() else "pending"
        logs = sorted(root.glob(f"n{n}-*.log"), key=lambda p: p.stat().st_mtime)
        if logs and status != "complete":
            lines = logs[-1].read_text(errors="replace").splitlines()
            if lines:
                status = lines[-1][:75]
        print(f"{n:5} {error:>7} {cells} {total:>10}  {status}")
    print("Shared X5 reference (20 demos/task)  26/50")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
