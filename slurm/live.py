"""Read-only dashboard for the original eight jobs. Run with system Python 3."""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

SHOTS = (1, 2, 5, 10, 20)
TASKS = "ABCDE"


def read(p, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def jobs(folder):
    p = folder / "jobs.txt"
    return p.read_text().splitlines() if p.exists() else []


def query(cmd):
    try:
        return subprocess.check_output(
            cmd, timeout=8, universal_newlines=True
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        print(cmd[0], "unavailable, showing saved results")
        return []


def states(ids):
    rows = {}
    if ids:
        key = ",".join(sorted({j.split("_")[0] for j in ids.values()}))
        for line in query(
            [
                "sacct",
                "-X",
                "-nP",
                "-j",
                key,
                "-o",
                "JobID%40,State%30,Elapsed,ExitCode",
            ]
        ):
            parts = line.split("|")
            if len(parts) == 4:
                rows[parts[0].strip()] = " ".join(p.strip() for p in parts[1:])
        for line in query(
            ["squeue", "-rh", "-u", os.environ["USER"], "-o", "%i %T %M %R"]
        ):
            job, _, value = line.strip().partition(" ")
            rows[job] = value
    return rows


def behavior(label, folder, group=TASKS, extra=""):
    wins = done = 0
    cells = []
    for k in TASKS:
        if k not in group:
            cells.append("-")
            continue
        vals = []
        for i in range(3, 13):
            r = read(folder / "rollouts" / f"ft-{k}-{i:02}.json", {})
            if (r.get("task"), r.get("init_index"), r.get("noise")) == (
                k,
                i,
                100 * ord(k) + i,
            ) and type(r.get("success")) is bool:
                vals.append(r["success"])
        wins += sum(vals)
        done += len(vals)
        cells.append(f"{sum(vals)}/{len(vals)}")
    sr = f"{100 * wins / done:.1f}%" if done else "-"
    error = read(folder / "heldout.json", {}).get("macro")
    err = f"{error:.5f}" if error is not None else "-"
    print(
        f"{label:<12} {err:>7}",
        *(c.rjust(5) for c in cells),
        f"{wins:2}/{done:<2} {sr:>6} {extra}",
    )


def main(runs):
    x = runs / "x67-598913a75b"
    m = runs / "mech-5d542f79d6"
    ids = dict(line.split() for line in jobs(m) if len(line.split()) == 2)
    for line in jobs(x):
        if line.strip().isdigit():
            for n in SHOTS:
                p = x / f"n{n}-{line.strip()}.log"
                if (
                    p.exists()
                    or not (x / f"n{n}/paired.json").exists()
                    or str(n) not in ids
                ):
                    ids[str(n)] = f"{line.strip()}_{n}"
    status = states(ids)
    print(
        datetime.now().strftime("%d %b %H:%M:%S"),
        "   Job ID    Slurm state / elapsed / exit or reason",
    )
    for key in ["E1", "E2", "E5"] + list(map(str, SHOTS)):
        job = ids.get(key)
        label = key if key.startswith("E") else f"X67 {key}-shot"
        value = status.get(job, "unknown") if job else "no submission record"
        print(f"{label:<13} {job or '-':<11} {value}")
    print("Model          Error     A     B     C     D     E Total    SR   Prior X7")
    behavior("X6+X5", runs / "bottom-4d3e351e76/X5")
    for n in SHOTS:
        old = read(runs / f"x7-f06dfe85ac/n{n}/results.json", {})
        behavior(
            f"X67 {n}-shot", x / f"n{n}", extra=f"{old['successes']}/50" if old else ""
        )
    for name in ("matched", "swapped", "zero"):
        behavior("E2 " + name, m / "E2" / name, "BE")
    behavior("X5 original", runs / "extended-0108b8fbab/X5")
    for k in TASKS:
        behavior("E5 omit " + k, m / "E5" / f"omit-{k}")
    print(
        "E1 instruction contrasts", len(read(m / "E1/frames.json", [])), "/ 64 frames"
    )
    for k, v in read(m / "E1/complete.json", {}).items():
        print(
            k,
            " ".join(
                f"{label}={v[key]:.4g}"
                for label, key in zip(
                    ("base", "ridge", "total", "repeat", "baseGap", "fitGap"),
                    (
                        "base",
                        "ridge",
                        "combined",
                        "repeat",
                        "base_wrong_minus_right",
                        "corrected_wrong_minus_right",
                    ),
                )
            ),
        )
    mat = read(m / "E5/matrix.json")
    if mat:
        print(
            "E5 deletion rows / evaluated columns A B C D E   max audit {:.2e}".format(
                max(mat["audit"].values())
            )
        )
        for k in TASKS:
            print(k, *(f"{mat['contribution'][k][j]:10.4g}" for j in TASKS))
    for key, job in ids.items():
        if status.get(job, "").startswith(
            ("RUNNING", "FAILED", "TIMEOUT", "OUT_OF_MEMORY")
        ):
            path = (
                m / f"{key}-{job}.log"
                if key.startswith("E")
                else x / f"n{key}-{job.split('_')[0]}.log"
            )
            if path.is_file():
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 1024))
                    print(
                        key,
                        f.read().decode(errors="replace").strip().split("\n")[-1][:72],
                    )


if __name__ == "__main__":
    main(Path(os.environ["VLU_STORE"]) / "runs")
