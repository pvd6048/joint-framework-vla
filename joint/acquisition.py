"""Measure the effect of complete demonstrations with calibration04 E5 frozen."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from joint.groot import base, capture, signature
from joint.mathops import encoder, solve, stats, mse
from joint.run import load, save

BUDGETS = (1, 5, 10, 20)
STAGES = {
    "A": (0, "ABC"),
    "B": (0, "ABC"),
    "C": (0, "ABC"),
    "D": (2, "ACD"),
    "E": (3, "ACDE"),
}


def split(task, eligible, used, seed):
    # Reserve the four previously probed unseen demos, also absent from calibration.
    unseen = sorted(set(eligible) - set(used))
    held = unseen[:4]
    pool = sorted(set(eligible) - set(held))
    if len(held) != 4 or len(pool) < max(BUDGETS):
        raise ValueError(f"Insufficient demonstrations for {task}")
    rng = torch.Generator().manual_seed(10000 * seed + ord(task))
    train = [
        pool[i]
        for i in torch.randperm(len(pool), generator=rng).tolist()[: max(BUDGETS)]
    ]
    return dict(train=train, test=held)


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def pin(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"Changed inputs: {path}. Use a fresh run name.")
    else:
        write(path, obj)


def collect(src, out, cfg, net):
    from vlu.data import load_demos, make_sample

    meta = cfg["manifest"]
    model, processor, mcfg = base(cfg["seed"])
    horizon = len(mcfg["action"].delta_indices)
    if (horizon, model.action_head.action_horizon) != (
        meta["horizon"],
        meta["model_horizon"],
    ):
        raise ValueError("Changed action layout")
    net.cuda()
    for task in STAGES:
        demos = load_demos(mcfg, (task,))[task]
        by_id = {}
        for j, t in demos.index:
            by_id.setdefault(j, []).append(t)
        used = load(src / f"{task}.pt")["demo"].unique().tolist()
        ids = split(task, by_id, used, cfg["seed"])
        pin(out / f"{task}.json", ids)
        for j in ids["test"] + ids["train"]:
            path = out / f"{task}-{j}.pt"
            if path.exists():
                continue
            rows = by_id[j]
            s = t = 0
            queries = []
            for start in range(0, len(rows), 2):
                torch.manual_seed(
                    cfg["seed"] * 10**10 + ord(task) * 10**7 + j * 10000 + start
                )
                samples = [
                    make_sample(processor, mcfg, demos, j, i)
                    for i in rows[start : start + 2]
                ]
                inputs = dict(processor.collator(samples)["inputs"])
                h, y = capture(model, inputs, horizon)
                with torch.no_grad():
                    x = net(h.flatten(0, 1).cuda().float()).cpu().double()
                y = y.flatten(0, 1).double()
                if j in ids["test"]:
                    queries.append((x, y))
                else:
                    a, b = stats(x, y)
                    s, t = s + a, t + b
            if queries:
                x, y = [torch.cat(parts) for parts in zip(*queries)]
                save(dict(x=x, y=y), path)
            else:
                save(dict(s=s, t=t, frames=len(rows)), path)
            print("CACHED", task, j, len(rows), "chunks", flush=True)
        del demos
    net.cpu()


def fit(src, out, lam):
    totals = {}
    test = {}
    for task in STAGES:
        ids = json.loads((out / f"{task}.json").read_text())
        if (
            len(ids["train"]) != 20
            or len(ids["test"]) != 4
            or len(set(ids["train"] + ids["test"])) != 24
        ):
            raise ValueError("Invalid split")
        s = t = frames = 0
        for n, j in enumerate(ids["train"], 1):
            data = load(out / f"{task}-{j}.pt")
            s, t = s + data["s"], t + data["t"]
            frames += data["frames"]
            if n in BUDGETS:
                totals[task, n] = (s, t, frames)
        test[task] = [load(out / f"{task}-{j}.pt") for j in ids["test"]]
    heads = {}
    result = {}
    for task, (stage, active) in STAGES.items():
        cal = load(src / "E5" / f"head{stage}.pt")
        if cal["active"] != active:
            raise ValueError("Unexpected calibration stage")
        ws = {"frozen": torch.zeros_like(cal["w"]), "cal8": cal["w"]}
        for n in BUDGETS:
            key = f"n{n}-{task}"
            s, t, _ = [sum(values) for values in zip(*(totals[k, n] for k in active))]
            heads[key] = ws[f"n{n}"] = solve(s, t, lam)
        losses = {
            label: [mse(q["x"] @ w, q["y"]).item() for q in test[task]]
            for label, w in ws.items()
        }
        avg = {label: sum(values) / len(values) for label, values in losses.items()}
        result[task] = dict(
            mean=avg,
            per_demo=losses,
            task_frames={str(n): totals[task, n][2] for n in BUDGETS},
        )
        print("HELDOUT", task, {k: round(v, 5) for k, v in avg.items()})
    overall = {k: sum(r["mean"][k] for r in result.values()) / len(result) for k in avg}
    print("HELDOUT macro", overall)
    write(out / "errors.json", dict(tasks=result, macro=overall))
    save(heads, out / "curve.pt")
    return heads


def report(src, out, seed):
    results = {}
    for task, (stage, _) in STAGES.items():
        results[task] = {}
        for label in ["frozen", "E5"] + [f"n{n}" for n in BUDGETS]:
            control = label in ("frozen", "E5")
            idx = stage if control else f"{label}-{task}"
            path = (
                (src / label if control else out) / "rollouts" / f"{idx}-{task}-00.json"
            )
            if control and not path.exists():
                results[task][label] = None
                continue
            row = json.loads(path.read_text())
            if (row["checkpoint"], row["task"], row["init_index"], row["noise"]) != (
                idx,
                task,
                0,
                seed * 10000 + 100 * ord(task),
            ) or type(row["success"]) is not bool:
                raise ValueError(f"Unmatched rollout {path}")
            results[task][label] = [row["success"], row["steps"]]
        print("PAIRED", task, results[task])
    write(out / "paired.json", results)


def main(src, out, revision):
    from joint.evaluate import evaluate

    out.mkdir(parents=True, exist_ok=True)
    e5 = src / "E5"
    cfg = json.loads((e5 / "config.json").read_text())
    meta = cfg["manifest"]
    if (
        not (e5 / "DONE").exists()
        or cfg["arm"] != "E5"
        or meta["limit"] != 8
        or any(meta[k] != v for k, v in signature().items())
    ):
        raise ValueError("Expected matching completed E5 calibration")
    projection = e5 / "projection.pt"
    pin(
        out / "plan.json",
        dict(
            revision=revision,
            source=str(src),
            projection=hashlib.sha256(projection.read_bytes()).hexdigest(),
            cfg=cfg,
        ),
    )
    net = encoder(meta["width"], cfg["p"])
    net.load_state_dict(load(projection))
    net.eval().requires_grad_(False)
    if not (out / "curve.pt").exists():
        collect(src, out, cfg, net)
        torch.cuda.empty_cache()
        fit(src, out, cfg["lam"])
    evaluate(e5, 1, curve=out)
    report(src, out, cfg["seed"])
    print("ACQUISITION COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("revision")
    a = parser.parse_args()
    torch.set_num_threads(1)
    main(**vars(a))
