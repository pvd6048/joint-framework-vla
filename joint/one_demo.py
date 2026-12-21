"""Fit one removable A-only head on observations recorded during expert replay."""

import json
import secrets
import subprocess
import threading

import numpy as np
import torch

from joint.acquisition import write
from joint.expert import KEYS, export_demo
from joint.followup import source
from joint.groot import Correction, base, capture
from joint.heads import build
from joint.mathops import mse, solve, stats
from joint.render import select_renderer
from joint.run import load, save


def replay_frame_table(template, frames, rows):
    n = len(rows) - 1
    if n < 1 or len(frames) != n + 1 or len(template) < n:
        raise ValueError("Incomplete replay")
    df = template.iloc[:n].copy()
    for i, key in enumerate(("video.image", "video.wrist_image")):
        df[key] = list(frames[:n, i])
    for k in KEYS:
        for prefix, values in [
            ("state", [r["state"][k] for r in rows[:-1]]),
            ("action", [r["command"][k] for r in rows[1:]]),
        ]:
            col = prefix + "." + k
            shape = np.asarray(df[col].iloc[0]).shape
            df[col] = [np.asarray(v, dtype=np.float32).reshape(shape) for v in values]
    return df


def features(model, processor, mcfg, root):
    from vlu.data import TaskDemos, load_demos, make_sample

    template = load_demos(mcfg, ("A",))["A"].episodes[0]
    rows = json.loads((root / "expert.json").read_text())
    df = replay_frame_table(template, np.load(root / "expert.npy"), rows)
    horizon = len(mcfg["action"].delta_indices)
    demo = TaskDemos("A", [df], horizon)
    if not demo.index:
        raise ValueError("No complete chunk")
    hs, ys = [], []
    for i in range(0, len(demo.index), 2):
        torch.manual_seed(6500 + i)
        samples = [
            make_sample(processor, mcfg, demo, *r) for r in demo.index[i : i + 2]
        ]
        h, y = capture(model, dict(processor.collator(samples)["inputs"]), horizon)
        hs.append(h.flatten(0, 1).float())
        ys.append(y.flatten(0, 1).double())
    return torch.cat(hs), torch.cat(ys)


@torch.no_grad()
def fit_one(net, h, y):
    z = net(h).double()
    w = solve(*stats(z, y), lam=1.0)
    if not torch.isfinite(w).all():
        raise ArithmeticError("Non-finite one-demo head")
    return w, {
        "rows": len(z),
        "before": mse(torch.zeros_like(y), y).item(),
        "after": mse(z @ w, y).item(),
    }


def compare(rows, ref, frames, expert):
    n = min(len(rows), len(ref)) - 1
    if n < 1:
        raise ValueError("Missing trajectory")

    def xyz(trace):
        return np.array([[r["state"][k][0] for k in "xyz"] for r in trace[: n + 1]])

    def commands(trace):
        return np.array([[r["command"][k] for k in KEYS] for r in trace[1 : n + 1]])

    dist = np.linalg.norm(xyz(rows) - xyz(ref), axis=1) * 1000
    u, v = commands(rows), commands(ref)
    return {
        "initial_pixels_equal": bool(np.array_equal(frames[0], expert[0])),
        "initial_state_equal": rows[0] == ref[0],
        "overlap_steps": n,
        "mean_xyz_mm": float(dist.mean()),
        "arm_mae": float(abs(u[:, :6] - v[:, :6]).mean()),
        "gripper_sign_disagreement": float(((u[:, 6] > 0) != (v[:, 6] > 0)).mean()),
    }


def run(runs, root):
    import zmq

    from vlu.eval.serve import Gr00tSimPolicyWrapper, NodePolicy, PolicyServer

    replay = root / "replay"
    replay.mkdir(exist_ok=True)
    export_demo(replay, record=True)
    result = {"expert": json.loads((replay / "results.json").read_text())}
    if not result["expert"]["success"]:
        raise RuntimeError("Expert replay failed. No imitation result.")
    ref = json.loads((replay / "expert.json").read_text())
    expert = np.load(replay / "expert.npy", mmap_mode="r")
    env = select_renderer()
    model, processor, mcfg = base(0)
    h, y = features(model, processor, mcfg, replay)
    corrections = {"adapter_only": None}
    for name in ("Z5", "P1"):
        path, cfg = source(runs, name)
        meta = cfg["manifest"]
        if (meta["horizon"], meta["model_horizon"]) != (
            len(mcfg["action"].delta_indices),
            model.action_head.action_horizon,
        ):
            raise ValueError("Horizon mismatch")
        net = build(meta, cfg["p"]).eval().requires_grad_(False)
        net.load_state_dict(load(path / "projection.pt"))
        w, metrics = fit_one(net, h, y)
        save(w, root / f"{name}.pt")
        result[name] = {"fit": metrics}
        print("FIT", name, metrics, flush=True)
        corrections[name] = Correction(
            net.cuda(), meta["horizon"], w.float().cuda(), meta["model_horizon"]
        )
    policy = Gr00tSimPolicyWrapper(NodePolicy(model, processor))
    token = secrets.token_hex(16)
    server = PolicyServer(policy=policy, host="127.0.0.1", port=0, api_token=token)

    def select(index, noise):
        torch.manual_seed(noise)
        return {}

    server.register_endpoint("select", select)
    port = server.socket.getsockopt_string(zmq.LAST_ENDPOINT).split(":")[-1]
    env.update(JOINT_TOKEN=token)
    threading.Thread(target=server.run, daemon=True).start()
    for name, hook in corrections.items():
        handle = (
            model.action_head.action_decoder.register_forward_hook(hook)
            if hook
            else None
        )
        try:
            subprocess.run(
                [
                    env["SIM_PY"],
                    "-u",
                    "-m",
                    "joint.drawer_sim",
                    str(root),
                    port,
                    name,
                    "6500",
                ],
                env=env,
                check=True,
            )
        finally:
            if handle is not None:
                handle.remove()
        if hook and not hook.calls:
            raise RuntimeError("Correction unused")
        trace = json.loads((root / f"{name}.json").read_text())
        metrics = compare(
            trace["trace"], ref, np.load(root / f"{name}.npy", mmap_mode="r"), expert
        )
        result.setdefault(name, {}).update(trace["result"], **metrics)
        print("DEMO", name, result[name], flush=True)
        write(root / "partial.json", result)
    result["matched_observations"] = all(
        result[k]["initial_pixels_equal"] and result[k]["initial_state_equal"]
        for k in corrections
    )
    write(root / "results.json", result)
