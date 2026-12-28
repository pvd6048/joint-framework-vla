"""Matched X5 deletion and drawer studies. The original study is read-only."""

import os
import sys
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.extended import SOURCE, Proprio, projection
from joint.ft_ridge import TASKS, read, summarize
from joint.groot import checkpoint_digest, matches
from joint.mathops import stats
from joint.paired_diag import study
from joint.run import load, save
from joint.xstudy import bank, task_data

ORIGINAL = "0108b8fbab2593cf641011069bfb3c5b4fdce842"
KEEP = "ACDE"
PHASES = ("deleted", "oracle", "readded")


def baseline(folder, group=TASKS, start=3, count=10):
    data = read(folder / "results.json")
    result = {}
    for k in group:
        rows = data["tasks"][k]
        if len(rows) != count:
            raise ValueError(k)
        for i, r in enumerate(rows, start):
            if (r["task"], r["init_index"], r["noise"], r["checkpoint"]) != (
                k,
                i,
                100 * ord(k) + i,
                "ft",
            ) or type(r["success"]) is not bool:
                raise ValueError(f"Unmatched start {k}-{i}")
            result[f"{k}-{i}"] = r
    return result


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unpaired inputs")
    result = {}
    for group in ("B", KEEP, *KEEP):
        pairs = [(r, b[key]) for key, r in a.items() if r["task"] in group]
        result[group] = {
            "n": len(pairs),
            "before": sum(r["success"] for r, s in pairs),
            "after": sum(s["success"] for r, s in pairs),
            "lost": [
                (r["task"], r["init_index"])
                for r, s in pairs
                if r["success"] and not s["success"]
            ],
            "gained": [
                (r["task"], r["init_index"])
                for r, s in pairs
                if s["success"] and not r["success"]
            ],
            "steps_differ": sum(r["steps"] != s["steps"] for r, s in pairs),
        }
    return result


def check(a, b):
    w = a["shared"]
    ref = b["shared"].to(w.device)
    if w.shape != ref.shape or len(w) != 4:
        raise ValueError("Wrong head layout")
    err = (w - ref).norm() / ref.norm().clamp_min(1e-12)
    if not torch.isfinite(err) or err > 1e-10:
        raise ArithmeticError(f"Head audit failed {err}")
    return err.item()


def prepare(root, src, timed, meta, device="cuda"):
    # No B records are read to build the retained weights or their oracle.
    records = {
        k: [(g.to(device), b.to(device)) for g, b in load(src / f"stats-{k}.pt")]
        for k in KEEP
    }
    deleted = bank(records, "X5")
    text = {s: v.to(device) for s, v in load(src / "codes.pt").items()}

    def rebuild(k):
        d, z, t = task_data(timed, meta, src, k, "X5", text, False, device)
        y = d["y"].to(device).double()
        return [stats(z[t == i], y[t == i]) for i in range(4)]

    oracle = bank({k: rebuild(k) for k in KEEP}, "X5")
    audit = {"deleted_vs_oracle": check(deleted, oracle)}
    # Replay the original B demonstrations from the experiment archive.
    records["B"] = rebuild("B")
    readded = bank(records, "X5")
    audit["readded_vs_original"] = check(readded, load(src / "fit.pt"))
    for phase, fit in zip(PHASES, (deleted, oracle, readded), strict=True):
        out = root / phase
        out.mkdir(exist_ok=True)
        save(fit, out / "fit.pt")
    audit["digests"] = {k: checkpoint_digest(root / k / "fit.pt") for k in PHASES}
    write(root / "audit.json", audit)
    print("AUDIT", audit)


def evaluate(out, src, fit, weights, meta, drawer):
    from joint.frozen import replay

    group, start, n = ("AD", 0, 3) if drawer else (TASKS, 3, 10)
    out.mkdir(exist_ok=True)

    def gpu(path):
        return {k: v.float().cuda() for k, v in load(path).items()}

    hook = Proprio("X5", gpu(fit), gpu(src / "codes.pt"), meta, out)
    hook.matrix = load(src / "matrix.pt").cuda()
    hook.net = hook.mapped
    for k in group:
        for i in range(start, start + n):
            if not (out / f"energy-{ord(k) * 100 + i}.json").exists() or (
                drawer and not (out / f"contact-{k}-{i}.json").exists()
            ):
                (out / "rollouts" / f"ft-{k}-{i:02}.json").unlink(missing_ok=True)
    os.environ.update(JOINT_RESET_START=str(start), JOINT_DRAWER_PROBE=str(int(drawer)))
    replay(
        out,
        {"seed": 0, "manifest": meta},
        TASKS,
        weights,
        correction=hook,
        resets=n,
        isolated=True,
    )
    hook.flush()
    if drawer:
        write(
            out / "contacts.json",
            {
                f"{k}-{i}": read(out / f"contact-{k}-{i}.json")["summary"]
                for k in group
                for i in range(n)
            },
        )
    summarize(out, n, True, group, start=start)


def verified_source(root):
    ext = root.parent / f"extended-{ORIGINAL[:10]}"
    src = ext / "X5"
    weights, meta, _ = study(root.parent, "FT0")
    plan = read(src / "plan.json")
    original_codes = root.parent / f"xstudy-{SOURCE[:10]}" / "X4/codes.pt"
    frozen, copied = load(original_codes), load(src / "codes.pt")
    if frozen.keys() != copied.keys() or any(
        not torch.equal(v, copied[k]) for k, v in frozen.items()
    ):
        raise ValueError("Instruction codes changed")
    if (
        not matches(meta)
        or meta["seed"] != 0
        or any(
            plan[k] != v
            for k, v in {
                "revision": ORIGINAL,
                "source": SOURCE,
                "arm": "X5",
                "model": meta["ft_sha256"],
                "group": TASKS,
                "start": 3,
                "count": 10,
                "control": False,
                "codes": checkpoint_digest(original_codes),
            }.items()
        )
        or not torch.equal(load(src / "matrix.pt"), projection(meta["width"]))
    ):
        raise ValueError("X5 source mismatch")
    return src, weights, meta, plan


def main(root, phase):
    if phase not in (*PHASES, "drawer", "prepare") or os.getenv("JOINT_ADAPTER"):
        raise ValueError(phase)
    src, weights, meta, plan = verified_source(root)
    drawer = phase == "drawer"
    before = baseline(src)
    pin(
        root / ("drawer-plan.json" if drawer else "delete-plan.json"),
        {
            "revision": os.environ["CHECK_REV"],
            "original": plan,
            "baseline": checkpoint_digest(src / "results.json"),
            "head": checkpoint_digest(src / "fit.pt"),
            "drawer": drawer,
        },
    )
    if phase == "prepare":
        prepare(root, src, root.parent / f"xstudy-{SOURCE[:10]}" / "timed", meta)
        return
    out = root / phase
    fit = src / "fit.pt" if drawer else out / "fit.pt"
    if (
        not drawer
        and checkpoint_digest(fit) != read(root / "audit.json")["digests"][phase]
    ):
        raise ValueError("Changed head")
    if not (out / "results.json").exists():
        evaluate(out, src, fit, weights, meta, drawer)
    if drawer:
        metrics = {}
        for name, folder in (
            ("X5", out),
            ("X4", src.parent / "drawer/X4"),
            ("target", src.parent / "drawer/target"),
        ):
            rows = baseline(folder, "AD", 0, 3)
            vals = read(folder / "contacts.json")
            for key, r in rows.items():
                if (vals[key]["success"], vals[key]["steps"]) != (
                    r["success"],
                    r["steps"],
                ):
                    raise ValueError(key)
            metrics[name] = vals
        write(root / "drawer-comparison.json", metrics)
    else:
        after = baseline(out)
        comparisons = {"vs_original": compare(before, after)}
        if phase != "deleted":
            comparisons["vs_deleted"] = compare(baseline(root / "deleted"), after)
        write(out / "paired.json", comparisons)
        print("PAIRED", phase, comparisons)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
