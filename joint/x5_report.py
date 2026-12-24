"""Live X5 study summary, standard library only."""

import json
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def report(root, ext):
    audit = root / "audit.json"
    if audit.exists():
        for key, value in read(audit).items():
            if key != "digests":
                print(key, value)
    print("Successes / completed     A     B     C     D     E     ACDE")
    for name in ("original", "deleted", "oracle", "readded"):
        folder = ext / "X5" if name == "original" else root / name
        rows = [read(p) for p in (folder / "rollouts").glob("ft-*.json")]
        counts = []
        for group in ("A", "B", "C", "D", "E", "ACDE"):
            wins = [r["success"] for r in rows if r["task"] in group]
            counts.append(f"{sum(wins)}/{len(wins)}".rjust(6))
        print(name.ljust(20), "".join(counts))
        path = folder / "paired.json"
        if name != "original" and path.exists():
            for ref, groups in read(path).items():
                print(
                    " ",
                    ref,
                    *(
                        f"{k} +{len(v['gained'])} -{len(v['lost'])} steps differ {v['steps_differ']}"
                        for k, v in groups.items()
                        if k in ("B", "ACDE")
                    ),
                )
    print("Drawer   Policy    Win   Closest_mm  Contact_steps  Peak_mm  Final_mm")
    for k in "AD":
        for i in range(3):
            row = root / "drawer" / f"contact-{k}-{i}.json"
            if row.exists():
                for label in ("X5", "X4", "target"):
                    r = (
                        read(row)["summary"]
                        if label == "X5"
                        else read(ext / "drawer" / label / "contacts.json")[f"{k}-{i}"]
                    )
                    print(
                        f"{k}-{i} {label:>11} {r['success']!s:>6} {r['nearest_midpoint_mm']:11.1f} {r['finger_steps']:14} {r['peak_open_mm']:8.1f} {r['final_open_mm']:9.1f}"
                    )
    for job in ("delete", "drawer"):
        logs = sorted(root.glob(job + "-*.log"), key=lambda f: f.stat().st_mtime)
        if logs:
            lines = logs[-1].read_text(errors="replace").strip().splitlines()
            print(logs[-1].name, lines[-1][:140] if lines else "starting")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
