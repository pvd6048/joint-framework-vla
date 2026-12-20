"""Read-only paired probes of the 1,000-update auxiliary LoRA checkpoint."""

import csv
import json
import os
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch

from joint.acquisition import write
from joint.aux_study import selection
from joint.auxiliary import LowRank, digest, practice_ids, select
from joint.groot import action_slice, base
from joint.run import load

SOURCE = "3b074e99b2eb00aab748a6fcafa801f85ac81bb4"
KINDS = ("text", "self", "image", "self")


def metrics(a, b):
    a, b = a.double(), b.double()
    shift = (b - a).norm() / a.norm().clamp_min(1e-12)

    def gram(x):
        x = x - x.mean(0)
        return x @ x.T

    x, y = gram(a), gram(b)
    denom = x.norm() * y.norm()
    return {
        "relative_shift": shift.item(),
        "cka_distance": 1 - (x * y).sum().item() / denom.item() if denom else None,
    }


@contextmanager
def disabled(adapters):
    saved = [m.scale for m in adapters]
    try:
        for m in adapters:
            m.scale = 0.0
        yield
    finally:
        for m, s in zip(adapters, saved):
            m.scale = s


@contextmanager
def hooks(model, valid):
    head = model.action_head
    total = head.action_horizon
    handles = []
    values = {}

    def record(key):
        def hook(module, args, out):
            values[key] = out[0] if isinstance(out, tuple) else out

        return hook

    def block_hook(name):
        def hook(module, args, out):
            real = action_slice(out.size(1), total, valid)
            h = args[0][:, real].float()
            update = values.pop("attention")[:, real].float()
            values[name] = out[:, real].float().mean(1)
            values["ratio." + name] = (
                update.norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-8)
            ).mean(1)

        return hook

    def decoder(module, args, out):
        real = action_slice(out.size(1), total, valid)
        values["decoder_input"] = args[0][:, real].float().mean(1)
        values["velocity"] = out[:, real, :7].float()

    try:
        layers = model.backbone.model.language_model.model.layers
        for i in range(12, 16):
            handles.append(layers[i].register_forward_hook(record(f"vlm{i}")))
        handles.append(head.vlln.register_forward_hook(record("vl")))
        for i, block in enumerate(head.model.transformer_blocks):
            handles.append(block.attn1.register_forward_hook(record("attention")))
            handles.append(
                block.register_forward_hook(block_hook(f"dit{i:02d}.{KINDS[i % 4]}"))
            )
        handles.append(head.action_decoder.register_forward_hook(decoder))
        yield values
    finally:
        for h in handles:
            h.remove()


def forward(model, inputs, seed, valid, store):
    store.clear()
    torch.manual_seed(seed)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
    ):
        result = model(dict(inputs))
    mask = result["action_mask"].bool()
    expected = torch.zeros_like(mask)
    expected[:, :valid, :7] = True
    if mask.size(1) != model.action_head.action_horizon or not torch.equal(
        mask, expected
    ):
        raise ValueError("Invalid LIBERO mask")
    store["loss"] = result["action_loss"][:, :valid, :7].float().mean((1, 2))
    ids = inputs["input_ids"]
    image = ids == model.backbone.model.config.image_token_index
    for key in ("vlm12", "vlm13", "vlm14", "vlm15", "vl"):
        x = store.pop(key).float()
        for label, which in (("image", image), ("text", ~image)):
            m = (which & inputs["attention_mask"].bool()).to(x.device).unsqueeze(-1)
            store[key + "." + label] = (x * m).sum(1) / m.sum(1).clamp_min(1)
    return {k: x.cpu() for k, x in store.items()}


def summarize(data):
    a, b = [{k: torch.cat(rows) for k, rows in d.items()} for d in data]
    layers = []
    for k in sorted(a):
        if k in ("loss", "swap") or k.startswith("ratio."):
            continue
        row = dict(layer=k, **metrics(a[k].flatten(1), b[k].flatten(1)))
        for label, d in zip(("base", "lora"), (a, b)):
            row[label + "_attention"] = (
                d["ratio." + k].mean().item() if k.startswith("dit") else None
            )
        layers.append(row)
    scores = {}
    for label, d in zip(("base", "lora"), (a, b)):
        scores[label + "_loss"] = d["loss"].mean().item()
        scores[label + "_swap_rms"] = (
            (d["velocity"] - d["swap"]).square().mean().sqrt().item()
        )
    return {"scores": scores, "layers": layers}


@torch.no_grad()
def main(out):
    from vlu.data import load_demos, make_sample
    from vlu.tasks import GOAL_TASK_NAMES, TASKS, instruction

    TASKS.update(dict(zip("FGHIJ", GOAL_TASK_NAMES[5:])))
    path = Path(os.environ["JOINT_ADAPTER"])
    record = load(path)
    if record["plan"]["revision"] != SOURCE or record["step"] != 1000:
        raise ValueError("Wrong training checkpoint")
    splits = json.loads((path.parent / "splits.json").read_text())
    tests = selection(out.parent / "acquisition01", False)["test"]
    sha = digest(path)
    model, proc, cfg = base(0)
    if digest(path) != sha:
        raise ValueError("Checkpoint changed")
    adapters = [m for m in model.modules() if isinstance(m, LowRank)]
    if len(adapters) != 64 or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected 32 frozen Q/V pairs")
    valid = len(cfg["action"].delta_indices)
    write(
        out / "source.json",
        {
            "adapter": sha,
            "training": SOURCE,
            "diagnostic": os.environ["LAYER_REV"],
            "valid": valid,
            "total": model.action_head.action_horizon,
        },
    )
    report = {}
    with hooks(model, valid) as store:
        for group in ("FGHIJ", "ABCDE"):
            for n, k in enumerate(group):
                demos = load_demos(cfg, (k,))[k]
                if k in splits:
                    practice_ids(demos.index, splits[k])
                    ids = splits[k][2]
                else:
                    ids = tests[k]
                picks = select(demos.index, ids, 64, 12345 + ord(k))
                if len(picks) != 64:
                    raise ValueError("Too few held-out frames")
                alt = group[(n + 1) % len(group)]
                data = [defaultdict(list), defaultdict(list)]
                for j in range(0, 64, 2):
                    seed = 12345 + 100 * ord(k) + j
                    for swapped in (False, True):
                        batch = [
                            make_sample(
                                proc,
                                cfg,
                                demos,
                                *row,
                                text=instruction(alt) if swapped else None,
                            )
                            for row in picks[j : j + 2]
                        ]
                        inputs = dict(proc.collator(batch)["inputs"])
                        with disabled(adapters):
                            frozen = forward(model, inputs, seed, valid, store)
                        adapted = forward(model, inputs, seed, valid, store)
                        for dest, values in zip(data, (frozen, adapted)):
                            if swapped:
                                dest["swap"].append(values["velocity"])
                            else:
                                for key, x in values.items():
                                    dest[key].append(x)
                report[k] = dict(**summarize(data), rows=picks, swap_task=alt)
                write(out / f"{k}.json", report[k])
                print("PROBED", k, report[k]["scores"])
                del demos
    with (out / "layers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", *report["A"]["layers"][0]])
        writer.writeheader()
        for k, r in report.items():
            writer.writerows(dict(task=k, **row) for row in r["layers"])
    write(out / "summary.json", {k: r["scores"] for k, r in report.items()})
    print("LAYER DIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
