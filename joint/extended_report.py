"""Read-only progress report. Only the Python standard library is required."""

import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def report(root, src):
    print("Arm   Error      A     B     C     D     E   Wins/done   Audit B")
    paired = []
    for arm in ("X4", "X5"):
        folder = root / arm
        source = src / arm if arm == "X4" else folder
        error = read(source / "heldout.json").get("macro")
        audit = read(source / "audit.json").get("relative_errors", {})
        rows = {}
        for path in (folder / "rollouts").glob("ft-*.json"):
            v = read(path)
            k, i = v["task"], v["init_index"]
            if (
                k not in "ABCDE"
                or i not in range(3, 13)
                or v["noise"] != 100 * ord(k) + i
                or (k, i) in rows
            ):
                raise ValueError(path)
            rows[k, i] = v["success"]
        paired.append(rows)

        def show(group, rows=rows):
            vals = [v for (k, _), v in rows.items() if k in group]
            return f"{sum(vals)}/{len(vals)}"

        print(
            arm,
            "pending" if error is None else f"{error:.5f}",
            *(f"{show(k):>5}" for k in "ABCDE"),
            f"{show('ABCDE'):>10}",
            f"{max(audit.values()):12.2e}" if audit else "-",
        )
    a, b = paired
    keys = a.keys() & b.keys()
    print(
        "Matched",
        len(keys),
        "X5-only wins",
        sum(b[k] and not a[k] for k in keys),
        "X4-only wins",
        sum(a[k] and not b[k] for k in keys),
    )
    print(
        "Drawer    Policy Success Closest_mm Contact_steps Bilateral_substeps Peak_open_mm"
    )
    for k in "AD":
        for i in range(3):
            for arm in ("X4", "target"):
                v = read(root / "drawer" / arm / f"contact-{k}-{i}.json").get("summary")
                if v:
                    print(
                        f"{k}-{i} {arm:>12} {v['success']!s:>7} {v['nearest_midpoint_mm']:10.1f} {v['finger_steps']:13} {v['bilateral_substeps']:18} {v['peak_open_mm']:12.1f}"
                    )
    for arm in ("X4", "drawer", "X5"):
        paths = sorted(root.glob(arm + "-*.log"), key=lambda p: p.stat().st_mtime)
        if paths:
            lines = paths[-1].read_text(errors="replace").splitlines()
            print(paths[-1].name, lines[-1][:130] if lines else "starting")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
