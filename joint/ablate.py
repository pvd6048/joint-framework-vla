"""Paired leave-one-block-out LoRA effects on the saved layer diagnostic probes."""

import csv
import json
import os
import sys
from pathlib import Path
from statistics import mean

import torch

from joint.acquisition import write
from joint.auxiliary import LowRank, digest
from joint.groot import action_slice, base
from joint.layers import KINDS, SOURCE, disabled
from joint.run import load

GROUPS = ("FGHIJ", "ABCDE")
LABELS = ["full", "base"] + [f"dit{i:02d}" for i in range(32)]


def interventions(model):
    pairs = [
        (b.attn1.to_q, b.attn1.to_v) for b in model.action_head.model.transformer_blocks
    ]
    all_layers = tuple(m for pair in pairs for m in pair)
    if (
        len(set(all_layers)) != 64
        or len(pairs) != 32
        or any(not isinstance(m, LowRank) or not m.scale for m in all_layers)
    ):
        raise ValueError("Expected 32 distinct enabled LoRA pairs")
    return [(), all_layers, *pairs]


def measure(model, inputs, seed, valid):
    head = model.action_head
    captured = []

    def hook(module, args, out):
        real = action_slice(out.size(1), head.action_horizon, valid)
        captured.append(out[:, real, :7].float())

    handle = head.action_decoder.register_forward_hook(hook)
    try:
        torch.manual_seed(seed)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
        ):
            result = model(dict(inputs))
    finally:
        handle.remove()
    (pred,) = captured
    mask = result["action_mask"].bool()
    expected = torch.zeros_like(mask)
    expected[:, :valid, :7] = True
    if mask.size(1) != head.action_horizon or not torch.equal(mask, expected):
        raise ValueError("Unexpected valid action dimensions")
    return pred, result["action_loss"][:, :valid, :7].float().mean((1, 2))


@torch.no_grad()
def paired(model, conditions, batches, seed, valid):
    values = []
    for off in conditions:
        with disabled(off):
            v, loss = measure(model, batches[0], seed, valid)
            swapped, _ = measure(model, batches[1], seed, valid)
        if not values:
            reference = v
        values.append(
            torch.stack(
                [
                    loss,
                    (v - swapped).square().mean((1, 2)),
                    (v - reference).square().mean((1, 2)),
                ],
                dim=1,
            )
        )
    x = torch.stack(values).cpu()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite probe")
    return x


def scores(samples):
    avg = samples.double().mean(1)
    result = {}
    for label, (loss, swap, shift) in zip(LABELS, avg.tolist(), strict=True):
        result[label] = {
            "loss": loss,
            "delta_loss": loss - avg[0, 0].item(),
            "swap_rms": swap**0.5,
            "delta_swap_rms": swap**0.5 - avg[0, 1].item() ** 0.5,
            "velocity_rms": shift**0.5,
        }
    return result


def summarize(report):
    rows = []
    for group in (*GROUPS, "ABCDEFGHIJ"):
        for i, label in enumerate(LABELS[2:]):
            data = [report[k][label] for k in group]
            rows.append(
                dict(
                    group=group,
                    block=i,
                    kind=KINDS[i % 4],
                    **{key: mean(d[key] for d in data) for key in data[0]},
                    tasks_hurt=sum(d["delta_loss"] > 0 for d in data),
                )
            )
        ranked = sorted(rows[-32:], key=lambda r: -r["delta_loss"])
        for rank, r in enumerate(ranked, 1):
            r["rank"] = rank
        print(
            "RANKING",
            group,
            "top three",
            [r["block"] for r in ranked[:3]],
            "block 12",
            next(row for row in ranked if row["block"] == 12),
        )
    return rows


def main(out, source):
    from vlu.data import load_demos, make_sample
    from vlu.tasks import GOAL_TASK_NAMES, TASKS, instruction

    TASKS.update(dict(zip("FGHIJ", GOAL_TASK_NAMES[5:])))
    info = json.loads((source / "source.json").read_text())
    path = Path(os.environ["JOINT_ADAPTER"])
    if (
        info["training"] != SOURCE
        or info["adapter"] != digest(path)
        or load(path)["step"] != 1000
    ):
        raise ValueError("Checkpoint mismatch")
    model, proc, cfg = base(0)
    valid = len(cfg["action"].delta_indices)
    if (
        (valid, model.action_head.action_horizon) != (info["valid"], info["total"])
        or any(p.requires_grad for p in model.parameters())
        or digest(path) != info["adapter"]
    ):
        raise ValueError("Model mismatch")
    conditions = interventions(model)
    write(
        out / "source.json",
        dict(**info, ablation=os.environ["ABL_REV"], source=str(source)),
    )
    report = {}
    for group in GROUPS:
        for k in group:
            prior = json.loads((source / f"{k}.json").read_text())
            rows = prior["rows"]
            if len(rows) != 64:
                raise ValueError("Expected 64 chunks")
            demo = load_demos(cfg, (k,))[k]
            samples = []
            for j in range(0, 64, 2):
                batches = []
                for text in (None, instruction(prior["swap_task"])):
                    batch = [
                        make_sample(proc, cfg, demo, *row, text=text)
                        for row in rows[j : j + 2]
                    ]
                    batches.append(dict(proc.collator(batch)["inputs"]))
                samples.append(
                    paired(model, conditions, batches, 12345 + 100 * ord(k) + j, valid)
                )
                if j % 16 == 14:
                    print("PROGRESS", k, j + 2, "/64")
            del demo
            samples = torch.cat(samples, dim=1)
            result = scores(samples)
            differences = {
                f"{name}_{key}": result[label][key] - prior["scores"][f"{name}_{key}"]
                for name, label in (("base", "base"), ("lora", "full"))
                for key in ("loss", "swap_rms")
            }
            print("REFERENCE DELTAS", k, differences)
            write(
                out / f"{k}.json",
                {
                    "results": result,
                    "reference_deltas": differences,
                    "rows": rows,
                    "swap_task": prior["swap_task"],
                    "sample_loss": dict(zip(LABELS, samples[:, :, 0].tolist())),
                },
            )
            report[k] = result
            print("ABLATED", k, "block 12", result["dit12"])
    summary = summarize(report)
    with (out / "ranking.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(sorted(summary, key=lambda r: (r["group"], r["rank"])))
    write(out / "summary.json", report)
    print("ABLATION COMPLETE")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
