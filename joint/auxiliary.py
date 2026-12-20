"""F–J only low-rank training on the GR00T action transformer's attention."""

import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch import nn

from joint.mathops import AUX
from joint.run import load, save
from joint.acquisition import pin, write


class LowRank(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.original = linear.requires_grad_(False)
        self.scale = alpha / rank
        kw = dict(device=linear.weight.device, dtype=torch.float32, bias=False)
        self.down = nn.Linear(linear.in_features, rank, **kw)
        self.up = nn.Linear(rank, linear.out_features, **kw)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        y = self.original(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            correction = self.up(self.down(x.float())) * self.scale
        return y + correction.to(y.dtype)


def attach(model, rank, alpha):
    model.eval().requires_grad_(False)
    layers = {}
    for i, block in enumerate(model.action_head.model.transformer_blocks):
        att = block.attn1
        for name in ("to_q", "to_v"):
            original = getattr(att, name)
            if not isinstance(original, nn.Linear):
                raise TypeError(f"Unexpected attention layer {i}.{name}")
            layer = LowRank(original, rank, alpha)
            setattr(att, name, layer)
            layers[f"{i}.{name}"] = layer
    if not layers:
        raise ValueError("No DiT adapters")
    return layers


def weights(layers):
    return {
        name: {
            key: getattr(layer, key).weight.detach().cpu().clone()
            for key in ("down", "up")
        }
        for name, layer in layers.items()
    }


@torch.no_grad()
def restore(layers, state):
    if layers.keys() != state.keys():
        raise ValueError("Different adapter layers")
    for name, layer in layers.items():
        for key in ("up", "down"):
            src = state[name][key]
            dest = getattr(layer, key).weight
            if src.shape != dest.shape or not torch.isfinite(src).all():
                raise ValueError(name)
            dest.copy_(src)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(model, path, expected):
    record = load(Path(path))
    plan = record["plan"]
    if (
        plan["signature"] != expected
        or plan["tasks"] != AUX
        or record["step"] != plan["steps"]
    ):
        raise ValueError("Adapter is incomplete or belongs to another setup")
    layers = attach(model, plan["rank"], plan["alpha"])
    restore(layers, record["weights"])
    model._joint_mixed_precision = True
    model.eval().requires_grad_(False)


def divide(rows):
    ids = sorted(set(i for i, _ in rows))
    if len(ids) < 6:
        raise ValueError("Need six auxiliary demos")
    n = (len(ids) + 1) // 2
    return ids[:n], ids[n:-2], ids[-2:]


def select(rows, ids, limit, seed):
    rng = random.Random(seed)
    pool = [r for r in rows if r[0] in ids]
    return sorted(rng.sample(pool, min(limit, len(pool))))


def update(loss, opt, params):
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite flow loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if any(p.grad is None for p in params):
        raise RuntimeError("Disconnected LoRA layer")
    norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise ArithmeticError("Zero adapter gradient")
    opt.step()
    return norm.item()


def gate(before, after):
    if set(before) != set(AUX) or set(after) != set(AUX):
        raise ValueError("Missing validation task")
    if any(not math.isfinite(x) or x <= 0 for x in before.values()) or any(
        not math.isfinite(x) or x < 0 for x in after.values()
    ):
        raise ValueError("Invalid validation loss")
    drop = 1 - sum(after.values()) / sum(before.values())
    improved = sum(after[k] < before[k] for k in AUX)
    return dict(
        relative_drop=drop,
        improved=improved,
        passed=drop >= 0.05 - 1e-12 and improved >= 4,
    )


def practice_ids(rows, saved):
    train, practice, held = saved
    if any(set(practice) & set(other) for other in (train, held)) or set(train) & set(
        held
    ):
        raise ValueError("Auxiliary demo leakage")
    if tuple(saved) != divide(rows):
        raise ValueError("Auxiliary split changed")
    return practice


def train(out, steps, seed=0, parent=None):
    import os
    from vlu.data import load_demos, make_sample
    from vlu.tasks import GOAL_TASK_NAMES, TASKS
    from joint.groot import base, signature

    if os.getenv("JOINT_ADAPTER"):
        raise ValueError("Start from original GR00T")
    out.mkdir(parents=True, exist_ok=True)
    TASKS.update(dict(zip(AUX, GOAL_TASK_NAMES[5:])))
    plan = dict(
        tasks=AUX,
        steps=steps,
        seed=seed,
        rank=8,
        alpha=16,
        lr=1e-4,
        batch=2,
        signature=signature(),
        revision=os.environ["AUX_REV"],
    )
    if parent:
        plan["parent"] = digest(parent / "adapter.pt")
    pin(out / "plan.json", plan)
    final = out / "adapter.pt"
    if final.exists():
        if load(final)["plan"] != plan:
            raise ValueError("Adapter mismatch")
        return
    model, proc, mcfg = base(seed)
    demos = load_demos(mcfg, tuple(AUX))
    splits = {k: divide(demos[k].index) for k in AUX}
    pin(out / "splits.json", {k: list(v) for k, v in splits.items()})
    if parent and json.loads((parent / "splits.json").read_text()) != json.loads(
        (out / "splits.json").read_text()
    ):
        raise ValueError("Split drift")
    pool = {k: [r for r in demos[k].index if r[0] in splits[k][0]] for k in AUX}

    print(
        "CHUNK BUDGET",
        {k: dict(available=len(pool[k]), draws=2 * (steps // len(AUX))) for k in AUX},
    )

    def loss(k, rows, noise):
        torch.manual_seed(noise)
        samples = [make_sample(proc, mcfg, demos[k], *row) for row in rows]
        inputs = dict(proc.collator(samples)["inputs"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(inputs)
        mask = result["action_mask"].bool()
        expected = torch.zeros_like(mask)
        expected[:, : len(mcfg["action"].delta_indices), :7] = True
        if not torch.equal(mask, expected):
            raise ValueError("Unexpected action mask")
        return result["action_loss"].float().sum() / mask.sum()

    @torch.no_grad()
    def validation():
        values = {}
        for k in AUX:
            rows = select(
                demos[k].index, splits[k][2], 32 if steps >= 1000 else 8, ord(k)
            )
            values[k] = sum(
                loss(k, rows[i : i + 2], 70000 + ord(k) * 100 + i).item()
                for i in range(0, len(rows), 2)
            ) / math.ceil(len(rows) / 2)
        return values

    before = validation()
    torch.manual_seed(seed)
    layers = attach(model, plan["rank"], plan["alpha"])
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) != 2 * len(layers):
        raise ValueError("Unexpected trainable parameters")
    print("TRAINABLE", sum(p.numel() for p in params), "AUX BEFORE", before)
    opt = torch.optim.AdamW(params, lr=plan["lr"])
    resume = out / "resume.pt"
    start = 0
    if resume.exists() or parent:
        continuing = not resume.exists()
        checkpoint = load(parent / "resume.pt" if continuing else resume)
        expected = plan.copy()
        if continuing:
            expected.pop("parent")
            expected["steps"] = 1000
            if checkpoint["step"] != 1000 or steps != 4000:
                raise ValueError("Expected 1000 to 4000 step extension")
        if checkpoint["plan"] != expected:
            raise ValueError("Changed training settings")
        restore(layers, checkpoint["weights"])
        opt.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["step"]
    for i in range(start, steps):
        rng = random.Random(seed * 1000000 + i)
        k = AUX[i % len(AUX)]
        val = loss(k, rng.sample(pool[k], 2), seed * 1000000 + i)
        norm = update(val, opt, params)
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == steps:
            print(
                "LORA",
                i + 1,
                k,
                val.item(),
                "grad",
                norm,
                "peak GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
        if (i + 1) % 50 == 0 or i + 1 == steps:
            save(
                dict(
                    plan=plan,
                    step=i + 1,
                    weights=weights(layers),
                    optimizer=opt.state_dict(),
                ),
                resume,
            )
    model.eval().requires_grad_(False)
    after = validation()
    print("AUX AFTER", after)
    decision = gate(before, after)
    print("VALIDATION GATE", decision)
    write(out / "validation.json", dict(before=before, after=after, **decision))
    save(dict(plan=plan, weights=weights(layers), step=steps), final)
    print("ADAPTER SAVED", digest(final))


if __name__ == "__main__":
    import sys

    train(
        Path(sys.argv[1]),
        int(sys.argv[2]),
        parent=Path(sys.argv[3]) if len(sys.argv) > 3 else None,
    )
