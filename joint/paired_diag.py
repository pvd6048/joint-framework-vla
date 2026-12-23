"""Matched open-loop flow probes and isolated LIBERO video replays."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from joint.ft_ridge import KINDS, read, validate
from joint.groot import Correction, action_slice, base, checkpoint_digest, signature
from joint.projectors import projector
from joint.run import load

ARMS = ("FT0", "FT1", "FT2", "FT3", "FT4", "target")
CHANNELS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def study(runs, arm):
    aux = runs / "aux-ft-34644d9093"
    target = runs / "compare-07e1fe6531/ft"
    plan = read(target / "plan.json")
    validate(plan, signature())
    meta = load(aux / "cache/manifest.pt")
    split = meta["selection"]
    for k in "ABCDE":
        if (
            split[k] != plan["selection"][k]
            or split["test"][k] != plan["selection"]["test"][k]
        ):
            raise ValueError("Unmatched heldout split")
    if (meta["horizon"], meta["dims"]) != (16, 7):
        raise ValueError("Unexpected token layout")
    weights = (target if arm == "target" else aux) / "weights.safetensors"
    digest = checkpoint_digest(weights)
    if arm != "target" and (
        digest != meta["ft_sha256"] or digest != read(aux / "checkpoint.json")["sha256"]
    ):
        raise ValueError("Auxiliary checkpoint mismatch")
    print("CHECKPOINT", arm, digest)
    hook = None
    if arm in KINDS:
        cfg = read(aux / arm / "config.json")
        record = load(aux / arm / "fit.pt")
        if cfg["sha256"] != digest or cfg["arm"] != arm or record["kind"] != KINDS[arm]:
            raise ValueError("Ridge provenance mismatch")
        net = projector(record["kind"], meta["width"], record["p"])
        net.load_state_dict(record["projection"])
        hook = Correction(
            net.eval().cuda(), 16, record["w"].float().cuda(), meta["model_horizon"]
        )
    return weights, meta, hook


def flow_errors(x, v, final, expert):
    # Trace the sampler's own states. Compare to a straight path with matched noise.
    if (
        x.shape != v.shape
        or len(x) != 4
        or final.shape != expert.shape
        or x.shape[1:] != final.shape
    ):
        raise ValueError("Unexpected flow dimensions")
    following = torch.cat([x[1:], final[None]])
    torch.testing.assert_close(x + v / 4, following, atol=0.02, rtol=0.01)
    u = expert - x[0]
    t = torch.arange(4).reshape(4, 1, 1) / 4
    return (v - u).square().mean(1), (x + (1 - t) * v - expert).abs().mean(1)


@torch.no_grad()
def trace(model, inputs, hook, seed):
    head = model.action_head
    xs, vs = [], []

    def state(module, args, kwargs):
        a = next(
            t
            for t in (*args, *kwargs.values())
            if torch.is_tensor(t) and t.ndim == 3 and t.shape[1] == head.action_horizon
        )
        xs.append(a[0, :16, :7].float().cpu().clone())

    def velocity(module, args, y):
        sl = action_slice(y.shape[1], head.action_horizon, 16)
        vs.append(y[0, sl, :7].float().cpu().clone())

    handles = []
    try:
        handles.append(
            head.action_encoder.register_forward_pre_hook(state, with_kwargs=True)
        )
        if hook is not None:
            handles.append(head.action_decoder.register_forward_hook(hook))
        handles.append(head.action_decoder.register_forward_hook(velocity))
        torch.manual_seed(seed)
        output = model.get_action(dict(inputs))["action_pred"].float().cpu()
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(xs), torch.stack(vs), output


def probe(out, arm, weights, meta, hook):
    from dataclasses import replace

    from gr00t.data.types import EmbodimentTag, MessageType

    from vlu.config import EMBODIMENT, RECIPE
    from vlu.data import extract_step_data, load_demos

    model, proc, cfg = base(0, weights)
    keys = cfg["action"].modality_keys
    tag = EmbodimentTag(EMBODIMENT)
    n = RECIPE.n_action_steps
    if not 1 <= n <= 16 or len(cfg["action"].delta_indices) != 16:
        raise ValueError("Unexpected action horizon")
    rows = []
    noises = []
    for task in "ABCDE":
        demos = load_demos(cfg, (task,))[task]
        for demo in meta["selection"]["test"][task]:
            df = demos.episodes[demo]
            if len(df) < 16:
                raise ValueError("Short demonstration")
            for i, step in enumerate(np.linspace(0, len(df) - 16, 6, dtype=int)):
                seed = 1000000 * ord(task) + 100 * demo + i
                torch.manual_seed(seed)
                sample = extract_step_data(df, int(step), cfg, tag)

                def process(s):
                    return proc(
                        [{"type": MessageType.EPISODE_STEP.value, "content": s}]
                    )

                truth = process(sample)["action"][:16, :7].float().cpu()
                inputs = proc.collator([process(replace(sample, actions={}))])["inputs"]
                if "action" in inputs:
                    raise ValueError("Expert leakage")
                x, v, pred = trace(model, inputs, hook, seed)
                noises.append(x[0].numpy())
                mse, mae = flow_errors(x, v, pred[0, :16, :7], truth)
                states = {k: a[None] for k, a in sample.states.items()}
                decoded = proc.decode_action(pred.numpy().copy(), tag, states)
                actions = np.concatenate([decoded[k][0] for k in keys], axis=-1)[:n]
                raw = np.concatenate([sample.actions[k] for k in keys], axis=-1)[:n]
                if actions.shape != raw.shape or raw.shape != (n, 7):
                    raise ValueError("Action shape")
                for c, name in enumerate(CHANNELS):
                    for t in range(4):
                        rows.append(
                            {
                                "task": task,
                                "demo": demo,
                                "frame": int(step),
                                "seed": seed,
                                "channel": name,
                                "flow_step": t + 1,
                                "velocity_mse": mse[t, c].item(),
                                "endpoint_mae": mae[t, c].item(),
                                "decoded_mae": float(
                                    abs(actions[:, c] - raw[:, c]).mean()
                                ),
                            }
                        )
        print("PROBED", arm, task)
    np.save(out / f"{arm}.npy", np.stack(noises))
    with (out / f"{arm}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out):
    ref = np.load(out / "FT0.npy")
    summary = {}
    for arm in ARMS:
        np.testing.assert_array_equal(np.load(out / f"{arm}.npy"), ref)
        with (out / f"{arm}.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = [
            tuple(
                r[k] for k in ("task", "demo", "frame", "seed", "channel", "flow_step")
            )
            for r in rows
        ]
        if arm == "FT0":
            reference = keys
        if keys != reference or len(keys) != 120 * 7 * 4:
            raise ValueError("Unpaired samples")
        a = np.array(
            [
                [r[k] for k in ("velocity_mse", "endpoint_mae", "decoded_mae")]
                for r in rows
            ],
            float,
        ).reshape(120, 7, 4, 3)
        if not np.isfinite(a).all():
            raise ValueError("Invalid errors")
        summary[arm] = {
            "velocity_mse_by_step": a[:, :, :, 0].mean((0, 1)).tolist(),
            "endpoint_mae_by_step": a[:, :, :, 1].mean((0, 1)).tolist(),
            "decoded_mae_by_channel": dict(
                zip(CHANNELS, a[:, :, 0, 2].mean(0).tolist())
            ),
        }
        print("FLOW", arm, summary[arm])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def video(out, arm, weights, meta, hook):
    import secrets
    import subprocess
    import threading

    import zmq

    from joint.render import select_renderer
    from vlu.eval.serve import Gr00tSimPolicyWrapper, NodePolicy, PolicyServer

    env = select_renderer()
    model, proc, _ = base(0, weights)
    if hook is not None:
        model.action_head.action_decoder.register_forward_hook(hook)
    token = secrets.token_hex(16)
    server = PolicyServer(
        policy=Gr00tSimPolicyWrapper(NodePolicy(model, proc)),
        host="127.0.0.1",
        port=0,
        api_token=token,
    )

    def select(index, noise):
        torch.manual_seed(noise)
        return {}

    server.register_endpoint("select", select)
    port = server.socket.getsockopt_string(zmq.LAST_ENDPOINT).split(":")[-1]
    env.update(JOINT_TOKEN=token)
    threading.Thread(target=server.run, daemon=True).start()
    for reset in (2, 0, 1):
        subprocess.run(
            [env["SIM_PY"], "-m", "joint.paired_sim", str(out), port, arm, str(reset)],
            env=env,
            timeout=900,
            check=True,
        )
    if hook and not hook.calls:
        raise RuntimeError("Inactive hook")


def montage(out):
    from joint.drawer import movie

    summary = {}
    for reset in (2, 0, 1):
        clips = []
        for arm in ("FT0", "FT1", "FT4", "target"):
            path = out / f"{arm}-{reset}"
            row = read(path.with_suffix(".json"))
            frames = np.load(path.with_suffix(".npy"), mmap_mode="r")
            if (row["task"], row["init_index"], row["noise"], len(frames)) != (
                "B",
                reset,
                6600 + reset,
                row["steps"] + 1,
            ):
                raise ValueError("Mismatched rollout")
            if clips:
                np.testing.assert_array_equal(frames[0], clips[0][1][0])
            clips.append(
                (
                    f"{arm} / {'success' if row['success'] else 'failed'} / {row['steps']} steps",
                    frames,
                )
            )
            summary[path.name] = row
        movie(out / f"B-{reset}.mp4", clips)
        for _, arr in clips:
            Path(arr.filename).unlink()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    mode, path, *args = sys.argv[1:]
    out = Path(path)
    if args:
        (arm,) = args
        if arm not in ARMS:
            raise ValueError(arm)
        {"flow": probe, "video": video}[mode](out, arm, *study(out.parent, arm))
    else:
        {"flow": report, "video": montage}[mode](out)
