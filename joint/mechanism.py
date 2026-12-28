"""E1 fixed-input instruction contrasts, E2 crossed heads, E5 leave-one-out effects."""

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from joint import extended, x7
from joint import xstudy as x
from joint.acquisition import pin, write
from joint.ft_ridge import TASKS, read, summarize
from joint.groot import action_slice, base, capture
from joint.mathops import stats
from joint.run import load, save
from joint.x5_checks import baseline, check, verified_source
from joint.x67 import PREVIOUS, RetryContext
from vlu.tasks import instruction

OTHER = {"B": "E", "E": "B"}


def contrast(y, v, d, yy, vv, dd):
    # y is expert minus base velocity. The two instructions share the target.
    torch.testing.assert_close(y + v, yy + vv, atol=0.0001, rtol=0.0001)

    def norm(a):
        return a.double().square().sum(-1).mean().item()

    return {
        "base": norm(v - vv),
        "ridge": norm(d - dd),
        "combined": norm(v + d - vv - dd),
        "base_wrong_minus_right": norm(yy) - norm(y),
        "corrected_wrong_minus_right": norm(yy - dd) - norm(y - d),
    }


def e1(out, src, weights, meta, text):
    from vlu.data import load_demos, make_sample

    model, proc, cfg = base(0, weights)
    head = model.action_head
    matrix = load(src / "matrix.pt").cuda()
    ws = load(src / "fit.pt")["shared"].float().cuda()
    rows = []
    for k, other in OTHER.items():
        demos = load_demos(cfg, (k,))[k]
        for j in meta["selection"]["test"][k]:
            df = demos.episodes[j]
            for i, step in enumerate(np.linspace(0, len(df) - 16, 8, dtype=int)):
                seed = ord(k) * 100000 + j * 100 + i
                draws = []
                for prompt in (k, other, k):
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    item = make_sample(
                        proc, cfg, demos, j, int(step), text=instruction(prompt)
                    )
                    inputs = dict(proc.collator([item])["inputs"])
                    enc = []
                    vs = []

                    def record(m, args, enc=enc):
                        enc.append(tuple(a.detach().cpu().clone() for a in args[:2]))

                    def velocity(m, args, value, vs=vs):
                        sl = action_slice(value.shape[1], head.action_horizon, 16)
                        vs.append(value[:, sl, :7].detach().float().cpu().clone())

                    a = head.action_encoder.register_forward_pre_hook(record)
                    b = head.action_decoder.register_forward_hook(velocity)
                    try:
                        torch.manual_seed(seed)
                        h, y = capture(model, inputs, 16)
                    finally:
                        a.remove()
                        b.remove()
                    ((noise, t),) = enc
                    (v,) = vs
                    if draws and not all(
                        torch.equal(a, b) for a, b in zip((noise, t), draws[0][3:])
                    ):
                        raise ValueError("Flow state changed during prompt swap")
                    flow = int(x.bins(t, head.num_timestep_buckets).item())
                    p = extended.state(
                        {
                            key: df["state." + key].iloc[int(step)]
                            for key in extended.KEYS
                        }
                    ).cuda()
                    h = h.float().cuda()
                    z = extended.augment(
                        x.features(h, text[instruction(prompt)]), h, p, matrix
                    )
                    draws.append((y, v, (z @ ws[flow]).cpu(), noise, t))
                right, wrong, repeat = draws
                row = {
                    "task": k,
                    "demo": j,
                    "frame": int(step),
                    "seed": seed,
                    "bin": flow,
                    **contrast(*right[:3], *wrong[:3]),
                    "repeat": contrast(*right[:3], *repeat[:3])["combined"],
                }
                rows.append(row)
            write(out / "frames.json", rows)
            print("PROBED", k, j, len(rows))
        del df, demos
    return {
        k: {
            key: float(np.mean([r[key] for r in rows if r["task"] == k]))
            for key in (
                "base",
                "ridge",
                "combined",
                "repeat",
                "base_wrong_minus_right",
                "corrected_wrong_minus_right",
            )
        }
        for k in OTHER
    }


def effects(original, changed, group):
    result = {}
    for k in group:
        pairs = [(v, changed[key]) for key, v in original.items() if v["task"] == k]
        result[k] = {
            "before": sum(a["success"] for a, b in pairs),
            "after": sum(b["success"] for a, b in pairs),
            "lost": [
                a["init_index"] for a, b in pairs if a["success"] and not b["success"]
            ],
            "gained": [
                a["init_index"] for a, b in pairs if not a["success"] and b["success"]
            ],
        }
    return result


def evaluate(out, heads, group):
    # One process per bank so the previous policy server cannot retain GPU memory.
    out.mkdir(exist_ok=True)
    if not (out / "results.json").exists():
        save({k: v.cpu() for k, v in heads.items()}, out / "bank.pt")
        torch.cuda.empty_cache()
        subprocess.run(
            [sys.executable, "-m", "joint.mechanism", str(out), "roll", group],
            check=True,
        )
    return baseline(out, group)


def roll(out, group):
    src, weights, meta, _ = verified_source(out.parents[1])
    text = {k: v.float().cuda() for k, v in load(src / "codes.pt").items()}
    heads = {k: v.cuda() for k, v in load(out / "bank.pt").items()}

    from joint.frozen import replay

    out.mkdir(exist_ok=True)
    hook = RetryContext("X5", heads, text, meta, out)
    hook.matrix = load(src / "matrix.pt").cuda()
    hook.net = hook.mapped
    for k in group:
        for i in range(3, 13):
            if not (out / f"energy-{100 * ord(k) + i}.json").exists():
                (out / "rollouts" / f"ft-{k}-{i:02}.json").unlink(missing_ok=True)
    os.environ.update(
        JOINT_RESET_START="3",
        JOINT_X67_RETRY="1",
        JOINT_DRAWER_PROBE="0",
        JOINT_MECH_GROUP=group,
    )
    replay(
        out,
        {"seed": 0, "manifest": meta},
        TASKS,
        weights,
        correction=hook,
        resets=10,
        isolated=True,
    )
    hook.flush()
    summarize(out, 10, True, group, start=3)
    return baseline(out, group)


def swap(heads):
    return {instruction(k): heads[instruction(other)] for k, other in OTHER.items()}


def e2(out, src, timed, meta, text, root):
    ref = root.parent / f"x7-{PREVIOUS[:10]}" / "n20"
    prior = read(ref / "plan.json")
    selected = {k: x7.support(meta["selection"], k, 20) for k in TASKS}
    if (
        prior["revision"] != PREVIOUS
        or prior["support"] != selected
        or prior["original"]["model"] != meta["ft_sha256"]
    ):
        raise ValueError("Unmatched X7 reference")
    heads, errors, _ = x7.fit(src, timed, meta, text, selected, "cuda")
    old = read(ref / "heldout.json")
    for k in TASKS:
        if not np.isclose(errors[k], old[k], rtol=1e-5):
            raise ValueError("X7 reproduction failed")
    result = {}
    for name, bank in (
        ("matched", heads),
        ("swapped", swap(heads)),
        ("zero", {k: torch.zeros_like(w) for k, w in heads.items()}),
    ):
        folder = out / name
        after = evaluate(folder, bank, "BE")
        if name == "matched":
            matched = after
        result[name] = effects(
            baseline(ref, "BE") if name == "matched" else matched, after, "BE"
        )
        result[name]["movement"] = movement(after)
        write(out / f"{name}.json", result[name])
        print("ARM", name, result[name])
    return result


def movement(rows):
    summary = {}
    for task in OTHER:
        vals = [r["bowl"] for r in rows.values() if r["task"] == task and r.get("bowl")]
        summary[task] = {"measured": len(vals)}
        for key in ("lift_mm", "stove_xy_mm", "cabinet_xy_mm"):
            a = [v[key] for v in vals if key in v]
            if a:
                summary[task][key] = float(np.mean(a))
    return summary


def contribution(z, t, w, deleted):
    total = 0.0
    for i in range(4):
        delta = z[t == i] @ (w[i] - deleted[i])
        total += delta.square().sum().item()
    return total / len(z)


def e5(out, src, timed, meta, text):
    original = baseline(src)
    records = {
        k: [(a.cuda(), b.cuda()) for a, b in load(src / f"stats-{k}.pt")] for k in TASKS
    }
    full = x.bank(records, "X5")
    check(full, load(src / "fit.pt"))
    fresh = {}
    for k in TASKS:
        d, z, t = x.task_data(timed, meta, src, k, "X5", text, False, "cuda")
        y = d["y"].double().cuda()
        fresh[k] = [stats(z[t == i], y[t == i]) for i in range(4)]
        del d, z, t, y
    deleted = {}
    audit = {}
    for k in TASKS:
        fit = x.bank(records, "X5", k)
        oracle = x.bank({j: fresh[j] for j in TASKS if j != k}, "X5")
        audit[k] = check(fit, oracle)
        deleted[k] = fit["shared"]
    del records, fresh
    matrix = {k: {} for k in TASKS}
    for j in TASKS:
        _, z, t = x.task_data(timed, meta, src, j, "X5", text, True, "cuda")
        for k in TASKS:
            matrix[k][j] = contribution(z, t, full["shared"], deleted[k])
    write(out / "matrix.json", {"audit": audit, "contribution": matrix})
    print("MATRIX", matrix)
    result = {}
    for k in "BCEAD":
        folder = out / f"omit-{k}"
        w = deleted[k].float()
        after = evaluate(folder, {s: w for s in text}, TASKS)
        result[k] = effects(original, after, TASKS)
        write(out / "behavior.json", result)
        print("OMITTED", k, result[k])
    return result


def main(root, arm):
    if os.getenv("JOINT_ADAPTER") or arm not in ("E1", "E2", "E5"):
        raise ValueError(arm)
    src, weights, meta, plan = verified_source(root)
    timed = root.parent / f"xstudy-{extended.SOURCE[:10]}" / "timed"
    out = root / arm
    out.mkdir(exist_ok=True)
    pin(
        out / "plan.json",
        {"revision": os.environ["MECH_REV"], "arm": arm, "source": plan},
    )
    text = {k: v.float().cuda() for k, v in load(src / "codes.pt").items()}
    if arm == "E1":
        result = e1(out, src, weights, meta, text)
    elif arm == "E2":
        result = e2(out, src, timed, meta, text, root)
    else:
        result = e5(out, src, timed, meta, text)
    write(out / "complete.json", result)
    print("COMPLETE", arm)


if __name__ == "__main__":
    if sys.argv[2] == "roll":
        roll(Path(sys.argv[1]), sys.argv[3])
    else:
        main(Path(sys.argv[1]), sys.argv[2])
