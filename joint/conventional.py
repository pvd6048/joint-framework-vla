"""Joint A–E supervised GR00T control. This model is never used by the deletion arm."""

import json
import math
import os
import random
import sys
from pathlib import Path

import torch

from joint.acquisition import pin, write
from joint.aux_study import selection
from joint.groot import base, signature
from joint.run import load, save

TASKS = "ABCDE"


def pools(demos, split, tasks=TASKS):
    result = {}
    for k in tasks:
        ids = set(split[k])
        rows = [row for row in demos[k].index if row[0] in ids]
        if ids & set(split["test"][k]) or ids != {r[0] for r in rows}:
            raise ValueError(f"Invalid train split {k}")
        result[k] = rows
    return result


def draw(pool, step, batch, tasks=TASKS):
    rng = random.Random(step)
    # Rotate the extra example so five consecutive batches are balanced.
    rows = [
        (k, rng.choice(pool[k]))
        for k in (tasks[(step * batch + i) % len(tasks)] for i in range(batch))
    ]
    rng.shuffle(rows)
    return rows


def loss(model, inputs, valid):
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
    ):
        result = model(inputs)
    mask = result["action_mask"].bool()
    expected = torch.zeros_like(mask)
    expected[:, :valid, :7] = True
    if mask.shape[1] != model.action_head.action_horizon or not torch.equal(
        mask, expected
    ):
        raise ValueError("Invalid action layout")
    return result["action_loss"][:, :valid, :7].float().sum(-1).mean(1)


def update(model, optimizer, schedule, params, microbatches, valid, accum, clip):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    count = 0
    for inputs in microbatches:
        value = loss(model, inputs, valid).mean() / (7 * accum)
        if not torch.isfinite(value):
            raise ArithmeticError("Non-finite loss")
        value.backward()
        total += value.detach().item()
        count += 1
    if count != accum:
        raise ValueError("Incomplete effective batch")
    norm = torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
    if norm.item() == 0:
        raise ArithmeticError("No gradient")
    optimizer.step()
    schedule.step()
    return total, norm.item()


def train(root, plan, tasks=TASKS, *, medium=False):
    from joint.medium import load_training, peak, resume_state
    from transformers import get_cosine_schedule_with_warmup
    from vlu.model import (
        gr00t_config,
        load_model,
        build_processor,
        modality_configs,
        trainable_named_parameters,
        save_weights,
        describe,
    )
    from vlu.data import load_demos, make_sample

    final = root / "weights.safetensors"
    if final.exists():
        print("FT already trained")
        return
    torch.manual_seed(0)
    cfg = gr00t_config()
    mcfg = modality_configs(cfg)
    model = load_model(cfg, None)
    processor = build_processor(cfg)
    processor.max_action_horizon = model.action_head.action_horizon
    valid = len(mcfg["action"].delta_indices)
    named = trainable_named_parameters(model)
    if not any(k.startswith("action_head.model.") for k in named) or not any(
        "language_model.model.layers." in k for k in named
    ):
        raise ValueError("Check trainable scope")
    for p in named.values():
        p.data = p.data.float()
    pin(root / "trainable.json", list(named))
    print("FT SCOPE", describe(model))
    params = list(named.values())
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in params if p.ndim >= 2], weight_decay=plan["wd"]),
            dict(params=[p for p in params if p.ndim < 2], weight_decay=0.0),
        ],
        lr=plan["lr"],
    )
    steps = plan["steps"]
    sched = get_cosine_schedule_with_warmup(
        opt, math.ceil(steps * plan["warmup"]), steps
    )
    resume = root / "resume.pt"
    start = 0
    if resume.exists():
        state = resume_state(resume) if medium else load(resume)
        if state["plan"] != plan or list(state["weights"]) != list(named):
            raise ValueError("Resume mismatch")
        with torch.no_grad():
            for k, p in named.items():
                p.copy_(state["weights"][k])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start = state["step"]
        del state
        print("FT RESUMED", start)
    demos = load_training(mcfg, tasks, plan) if medium else load_demos(mcfg, tuple(tasks))
    if "aux_splits" in plan:
        from joint.auxiliary import practice_ids

        for k in tasks:
            practice_ids(demos[k].index, plan["aux_splits"][k])
    pool = pools(demos, plan["selection"], tasks)
    batch, micro = plan["batch"], plan["micro"]
    model.train()

    def batches(rows):
        for j in range(0, batch, micro):
            examples = [
                make_sample(processor, mcfg, demos[k], *row)
                for k, row in rows[j : j + micro]
            ]
            yield dict(processor.collator(examples)["inputs"])

    for i in range(start, steps):
        torch.manual_seed(i + 1)
        value, norm = update(
            model,
            opt,
            sched,
            params,
            batches(draw(pool, i, batch, tasks)),
            valid,
            batch // micro,
            plan["clip"],
        )
        if i == start or (i + 1) % 50 == 0 or i + 1 == steps:
            print(
                "FT STEP",
                i + 1,
                "loss",
                value,
                "norm",
                norm,
                "lr",
                sched.get_last_lr()[0],
                "GiB",
                torch.cuda.max_memory_allocated() / 2**30,
            )
        if (i + 1) % 500 == 0 and i + 1 < steps:
            save(
                dict(
                    step=i + 1,
                    weights={k: p.detach() for k, p in named.items()},
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    plan=plan,
                ),
                resume,
            )
            print("FT CHECKPOINT", i + 1)
            if medium:
                peak(i + 1)
    if medium:
        import gc
        # Drop decoded image views and optimizer state before CPU serialization.
        del demos, pool, opt, sched
        gc.collect()
        peak("before-export")
    save_weights(model, final)
    if medium:
        peak("export")
    print("FT TRAINED")


@torch.no_grad()
def heldout(root, plan, tasks=TASKS, filename="heldout.json"):
    from vlu.data import load_demos, make_sample
    from joint.mathops import AUX

    model, proc, mcfg = base(0, root / "weights.safetensors")
    valid = len(mcfg["action"].delta_indices)
    split = plan["selection"]
    scores = {}
    for n, k in enumerate(tasks, 0 if tasks == AUX else len(AUX)):
        d = load_demos(mcfg, (k,))[k]
        # Replicate cache ordering, including an odd final training row at the boundary.
        rows = [r for r in d.index if r[0] in split[k]]
        start = len(rows)
        by_demo = {j: [] for j in split["test"][k]}
        rows.extend(r for r in d.index if r[0] in by_demo)
        for i in range(start - start % 2, len(rows), 2):
            torch.manual_seed(n * 100000 + i)
            chunk = rows[i : i + 2]
            examples = [make_sample(proc, mcfg, d, *row) for row in chunk]
            values = loss(model, dict(proc.collator(examples)["inputs"]), valid)
            for (j, _), v in zip(chunk, values.tolist(), strict=True):
                if j in by_demo:
                    by_demo[j].append(v)
        scores[k] = sum(sum(v) / len(v) for v in by_demo.values()) / len(by_demo)
        print("FT HELDOUT", k, scores[k])
        del d
    scores["macro"] = sum(scores.values()) / len(scores)
    write(root / filename, scores)
    print("FT HELDOUT macro", scores["macro"])


def evaluate(root, plan):
    from joint.frozen import replay

    replay(
        root,
        dict(seed=0, manifest=plan["signature"]),
        TASKS,
        root / "weights.safetensors",
    )
    results = {}
    for k in TASKS:
        row = json.loads((root / "rollouts" / f"ft-{k}-00.json").read_text())
        if (row["task"], row["checkpoint"], row["init_index"], row["noise"]) != (
            k,
            "ft",
            0,
            ord(k) * 100,
        ) or type(row["success"]) is not bool:
            raise ValueError(k)
        results[k] = int(row["success"])
    write(root / "results.json", dict(acquisition=results))
    print("FT BEHAVIOR", results)


def main(root, phase):
    from vlu.config import RECIPE

    if os.getenv("JOINT_ADAPTER"):
        raise ValueError("FT must start from original GR00T")
    plan = dict(
        revision=os.environ["STUDY_REV"],
        signature=signature(),
        selection=selection(root.parent.parent / "acquisition01", False),
        steps=RECIPE.learn_steps,
        batch=RECIPE.batch_size,
        micro=4,
        lr=RECIPE.lr,
        wd=RECIPE.weight_decay,
        warmup=RECIPE.warmup_ratio,
        clip=RECIPE.max_grad_norm,
    )
    pin(root / "plan.json", plan)
    if plan["batch"] % plan["micro"]:
        raise ValueError("Batch size mismatch")
    {"train": train, "heldout": heldout, "eval": evaluate}[phase](root, plan)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
