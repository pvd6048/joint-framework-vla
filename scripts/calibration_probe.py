"""Read-only checks of calibration04. No training or simulation jobs are invoked."""

import json
from pathlib import Path
import sys

import torch
from joint.groot import Correction, action_slice, base, signature
from joint.mathops import encoder, mse, solve, stats
from joint.run import load

STAGES = (
    ("A", 0, "ABC"),
    ("B", 0, "ABC"),
    ("C", 0, "ABC"),
    ("D", 2, "ACD"),
    ("E", 3, "ACDE"),
)
SCALES = (0.0, 0.1, 0.5, 1.0)


def loo(task, active, X, Y, ids, lam):
    # Refit from other demonstrations, excluding all action tokens from this demo.
    if ids.unique().numel() < 2:
        raise ValueError("Need multiple demos")
    pred = torch.empty_like(Y[task])
    for demo in ids.unique():
        held = ids == demo
        x, y = [
            torch.cat([data[k][~held] if k == task else data[k] for k in active])
            for data in (X, Y)
        ]
        pred[held] = X[task][held] @ solve(*stats(x, y), lam)
    return [round(mse(a * pred, Y[task]).item(), 5) for a in SCALES]


def cached(root, cfg, net):
    data = {k: load(root / f"{k}.pt") for k in "ABCDE"}
    X = {k: net(v["h"].float()).double() for k, v in data.items()}
    Y = {k: v["y"].double() for k, v in data.items()}
    for task, i, active in STAGES:
        ids = data[task]["demo"]
        w = load(root / "E5" / f"head{i}.pt")["w"].double()
        err = loo(task, active, X, Y, ids, cfg["lam"])
        print(
            "CACHE",
            task,
            "demos",
            len(ids.unique()),
            "fit",
            round(mse(X[task] @ w, Y[task]).item(), 5),
            "heldout 0/.1/.5/1",
            err,
        )
        for arm in ["frozen", "E5"]:
            file = root / arm / "rollouts" / f"{i}-{task}-00.json"
            if file.exists():
                r = json.loads(file.read_text())
                if (r["task"], r["checkpoint"], r["init_index"], r["noise"]) != (
                    task,
                    i,
                    0,
                    cfg["seed"] * 10000 + 100 * ord(task),
                ):
                    raise ValueError(file)
                print("ROLLOUT", task, arm, r["success"], r["steps"])
    return data


def check_flow(model, inputs, net, w, valid, seed):
    total = model.action_head.action_horizon
    outputs = []
    norms = []
    for a in SCALES:

        def observe(module, args, out):
            real = action_slice(out.shape[1], total, valid)
            if a == 0:
                v = out[:, real, :7].float()
                d = net(args[0][:, real].float()) @ w
                norms.append(
                    torch.stack([d.norm(dim=-1).mean(), v.norm(dim=-1).mean()])
                )
                return out
            return Correction(net, valid, a * w, total)(module, args, out)

        handle = model.action_head.action_decoder.register_forward_hook(observe)
        try:
            torch.manual_seed(seed)
            outputs.append(model.get_action(dict(inputs))["action_pred"].float().cpu())
        finally:
            handle.remove()
    if len(norms) != model.action_head.num_inference_timesteps:
        raise ValueError("Unexpected flow step count")
    return outputs, torch.stack(norms).cpu()


def open_loop(root, cfg, net, data):
    from dataclasses import replace
    import numpy as np
    from gr00t.data.types import EmbodimentTag, MessageType
    from vlu.config import EMBODIMENT, RECIPE
    from vlu.data import load_demos, extract_step_data

    if any(cfg["manifest"][k] != v for k, v in signature().items()):
        raise ValueError("Model/data signature changed")
    model, processor, mcfg = base(cfg["seed"])
    tag = EmbodimentTag(EMBODIMENT)
    keys = mcfg["action"].modality_keys
    valid = len(mcfg["action"].delta_indices)
    if (valid, model.action_head.action_horizon) != (
        cfg["manifest"]["horizon"],
        cfg["manifest"]["model_horizon"],
    ):
        raise ValueError("Changed action layout")
    net.cuda()
    for task, i, _ in STAGES:
        w = load(root / "E5" / f"head{i}.pt")["w"].float().cuda()
        demos = load_demos(mcfg, (task,))[task]
        used = set(data[task]["demo"].tolist())
        choices = [
            j
            for j, df in enumerate(demos.episodes)
            if j not in used and len(df) >= valid
        ]
        if len(choices) < 4:
            raise ValueError("Need four unseen demonstrations")
        measures = []
        norms = []
        for n, j in enumerate(choices[:4]):
            df = demos.episodes[j]
            step = (len(df) - valid) * (n + 1) // 5
            sample = extract_step_data(df, step, mcfg, tag)
            raw = np.concatenate([sample.actions[k] for k in keys], axis=-1)
            states = {k: v[None] for k, v in sample.states.items()}

            def decode(arr):
                decoded = processor.decode_action(arr.numpy().copy(), tag, states)
                return np.concatenate([decoded[k][0] for k in keys], axis=-1)

            def process(s):
                return processor(
                    [{"type": MessageType.EPISODE_STEP.value, "content": s}]
                )

            roundtrip = decode(process(sample)["action"][None].float())
            # Remove expert actions before inference.
            inputs = processor.collator([process(replace(sample, actions={}))])[
                "inputs"
            ]
            if "action" in inputs:
                raise ValueError("Expert action in inference inputs")
            outs, mag = check_flow(
                model, inputs, net, w, valid, 90000 + 100 * ord(task) + n
            )
            preds = np.stack([decode(o) for o in outs])[:, : RECIPE.n_action_steps]
            truth = raw[: RECIPE.n_action_steps]
            if not np.isfinite(preds).all() or not np.isfinite(roundtrip).all():
                raise ValueError("Nonfinite action")
            measures.append(
                (
                    abs(roundtrip - raw).max(),
                    abs(preds[:, :, :6] - truth[:, :6]).mean((1, 2)),
                    (np.sign(preds[:, :, 6] - 0.5) != np.sign(truth[:, 6] - 0.5)).mean(
                        1
                    ),
                )
            )
            norms.append(mag)
        mean = torch.stack(norms).mean(0)
        print(
            "PROBE",
            task,
            "demo IDs",
            choices[:4],
            "max roundtrip error",
            max(m[0] for m in measures),
            "rho by step",
            (mean[:, 0] / mean[:, 1].clamp_min(1e-12)).numpy().round(4),
        )
        print(
            "ACTION",
            task,
            "0/.1/.5/1 arm MAE",
            np.mean([m[1] for m in measures], 0).round(5),
            "gripper disagreement",
            np.mean([m[2] for m in measures], 0).round(4),
        )
        del demos


@torch.no_grad()
def main(root):
    cfg = json.loads((root / "E5/config.json").read_text())
    net = encoder(cfg["manifest"]["width"], cfg["p"])
    net.load_state_dict(load(root / "E5/projection.pt"))
    net.eval()
    data = cached(root, cfg, net)
    if "--cached-only" not in sys.argv:
        open_loop(root, cfg, net, data)
    print("PROBE COMPLETE")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
