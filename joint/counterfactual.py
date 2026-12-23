"""Swap only the destination instruction on replayed LIBERO B observations."""

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from joint.cf_replay import KEYS, PHASES
from vlu.tasks import GOAL_TASK_NAMES

ARMS = ("FT0", "FT1", "FT2", "FT3", "FT4", "target")
PROMPTS = {k: GOAL_TASK_NAMES[ord(k) - 65].replace("_", " ") for k in "BIE"}
PAIRS = (("B", "I"), ("B", "E"), ("I", "E"), ("B", "repeat"))
SEEDS = (6600, 16600, 26600)


def contexts():
    for src in ("target", "FT1"):
        for r in range(3):
            for phase in PHASES:
                for seed in SEEDS:
                    yield src, r, phase, seed + r


def replay(out):
    from joint.render import select_renderer

    env = select_renderer()
    for src in ("target", "FT1"):
        for r in range(3):
            subprocess.run(
                [env["SIM_PY"], "-u", "-m", "joint.cf_replay", str(out), src, str(r)],
                env=env,
                timeout=420,
                check=True,
            )
    (out / "instructions.json").write_text(json.dumps(PROMPTS, indent=2))


def predict(policy, head, obs, language, text, seed):
    import torch

    from joint.groot import action_slice

    noise = []
    velocity = []

    def record_noise(module, args, kwargs):
        if not noise:
            x = next(
                t
                for t in (*args, *kwargs.values())
                if torch.is_tensor(t)
                and t.ndim == 3
                and t.shape[1] == head.action_horizon
            )
            noise.append(x.detach().float().cpu().clone())

    def record_velocity(module, args, y):
        sl = action_slice(y.shape[1], head.action_horizon, 16)
        velocity.append(y[0, sl, :7].detach().float().cpu().clone())

    h = head.action_encoder.register_forward_pre_hook(record_noise, with_kwargs=True)
    g = head.action_decoder.register_forward_hook(record_velocity)
    try:
        inputs = {k: a.copy() for k, a in obs.items()}
        inputs[language] = (text,)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with torch.no_grad():
            actions, _ = policy.get_action(inputs)
        a = np.stack(
            [np.asarray(actions["action." + k])[0].reshape(-1) for k in KEYS], axis=-1
        )
        v = torch.stack(velocity).numpy()
        if (
            a.shape != (16, 7)
            or v.shape != (4, 16, 7)
            or not np.isfinite(a).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError(f"Invalid predictions {a.shape} {v.shape}")
        return a, v, noise[0].numpy()
    finally:
        h.remove()
        g.remove()


def run(out, arm):
    from joint.groot import base
    from joint.paired_diag import study
    from vlu.eval.serve import Gr00tSimPolicyWrapper, NodePolicy

    weights, meta, hook = study(out.parent, arm)
    model, processor, cfg = base(0, weights)
    node = NodePolicy(model, processor)
    policy = Gr00tSimPolicyWrapper(node)
    head = model.action_head
    if (
        head.action_horizon != meta["model_horizon"]
        or len(cfg["action"].delta_indices) != 16
    ):
        raise ValueError("Horizon mismatch")
    if hook:
        head.action_decoder.register_forward_hook(hook)
    samples = []
    for src, r, phase, seed in contexts():
        with np.load(out / f"{src}-{r}-{phase}.npz") as data:
            obs = dict(data)
        draws = [
            predict(policy, head, obs, node.language_key, PROMPTS[k], seed)
            for k in "BIEB"
        ]
        for d in draws[1:]:
            np.testing.assert_array_equal(d[2], draws[0][2])
        samples.append(
            (
                np.stack([d[0] for d in draws]),
                np.stack([d[1] for d in draws]),
                draws[0][2],
            )
        )
        if len(samples) % 12 == 0:
            print("PROBED", arm, src, r, len(samples), "/ 72")
    if hook and hook.calls != len(samples) * 16:
        raise ValueError("Correction hook count mismatch")
    a, v, n = map(np.stack, zip(*samples))
    np.savez(out / f"{arm}.npz", actions=a, velocity=v, noise=n)
    print("POLICY COMPLETE", arm)


def rms(a):
    return float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))


def contrast(a, v, n):
    d = a[0, :n] - a[1, :n]
    row = {
        "xyz_rms": rms(d[:, :3]),
        "rotation_rms": rms(d[:, 3:6]),
        "gripper_mae": float(abs(d[:, 6]).mean()),
        "gripper_disagreement": float(
            np.mean((a[0, :n, 6] < 0.5) != (a[1, :n, 6] < 0.5))
        ),
    }
    for i, k in enumerate("xyz"):
        row["mean_delta_" + k] = float(d[:, i].mean())
    for t, dv in enumerate(v[0] - v[1], 1):
        row[f"flow_{t}_rms"] = rms(dv)
    return row


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(out):
    from vlu.config import RECIPE

    n = RECIPE.n_action_steps
    with np.load(out / "target.npz") as target:
        target_actions = target["actions"]
    rows = []
    raw = []
    for arm in ARMS:
        with np.load(out / f"{arm}.npz") as data:
            a, v, noise = (data[k] for k in ("actions", "velocity", "noise"))
        if arm == ARMS[0]:
            reference = noise
        np.testing.assert_array_equal(noise, reference)
        for ctx, ac, vel, ref in zip(contexts(), a, v, target_actions, strict=True):
            src, r, phase, seed = ctx
            for i, (x, y) in enumerate(PAIRS):
                ix = [(0, 1), (0, 2), (1, 2), (0, 3)][i]
                delta = contrast(ac[list(ix)], vel[list(ix)], n)
                diff = ac[ix[0], :n, :3] - ac[ix[1], :n, :3]
                goal = ref[ix[0], :n, :3] - ref[ix[1], :n, :3]
                delta["target_contrast_rmse"] = rms(diff - goal)
                delta["target_contrast_dot"] = float(np.mean(diff * goal))
                rows.append(
                    dict(
                        arm=arm,
                        source=src,
                        reset=r,
                        phase=phase,
                        seed=seed,
                        pair=x + "-" + y,
                        **delta,
                    )
                )
            for label, action in zip(("B", "I", "E", "repeat"), ac, strict=True):
                raw.append(
                    dict(
                        arm=arm,
                        source=src,
                        reset=r,
                        phase=phase,
                        seed=seed,
                        prompt=label,
                        **{
                            k: float(u)
                            for k, u in zip(KEYS, action[:n].mean(0), strict=True)
                        },
                    )
                )
    write(out / "contrasts.csv", rows)
    write(out / "commands.csv", raw)
    summary = []
    for src in ("target", "FT1"):
        for arm in ARMS:
            for phase in PHASES:
                for x, y in PAIRS:
                    pair = x + "-" + y
                    group = [
                        z
                        for z in rows
                        if (z["source"], z["arm"], z["phase"], z["pair"])
                        == (src, arm, phase, pair)
                    ]
                    if len(group) != 9:
                        raise ValueError("Missing pairs")
                    summary.append(
                        dict(
                            source=src,
                            arm=arm,
                            phase=phase,
                            pair=pair,
                            **{k: float(np.mean([z[k] for z in group])) for k in delta},
                        )
                    )
    write(out / "summary.csv", summary)
    print("Mean XYZ command RMS | source arm phase B-I B-E I-E B-repeat")
    for i in range(0, len(summary), 4):
        z = summary[i]
        print(
            "SWAP",
            z["source"],
            z["arm"],
            z["phase"],
            *[round(y["xyz_rms"], 5) for y in summary[i : i + 4]],
        )
    print("COMPLETE", out)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    mode = sys.argv[2]
    if mode in ARMS:
        run(out, mode)
    else:
        {"report": report, "replay": replay}[mode](out)
