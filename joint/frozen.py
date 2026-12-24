"""Replay calibration with frozen GR00T only, writing to an independent directory."""

import argparse
import json
from pathlib import Path
import secrets
import subprocess
import threading

import torch

from joint.groot import base, matches
from joint.mathops import STREAM
from joint.render import select_renderer


def compare(source, out, seed):
    rows = []
    for checkpoint, (_, seen) in enumerate(STREAM):
        for task in seen:
            name = f"{checkpoint}-{task}-00.json"
            pair = {}
            for label, root in (("frozen", out), ("E5", source)):
                path = root / "rollouts" / name
                if not path.exists() and label == "E5":
                    continue
                record = json.loads(path.read_text())
                if (
                    record["task"],
                    record["checkpoint"],
                    record["init_index"],
                    record["noise"],
                ) != (task, checkpoint, 0, seed * 10000 + 100 * ord(task)) or type(
                    record["success"]
                ) is not bool:
                    raise ValueError(f"Invalid or unmatched rollout {path}")
                pair[label] = dict(success=record["success"], steps=record["steps"])
            rows.append(dict(checkpoint=checkpoint, task=task, **pair))
    print("checkpoint task frozen E5 (success/steps)")
    for row in rows:
        print(
            row["checkpoint"],
            row["task"],
            *[
                f"{int(row[k]['success'])}/{row[k]['steps']}" if k in row else "pending"
                for k in ("frozen", "E5")
            ],
        )
    print(
        "Matched",
        sum("E5" in r for r in rows),
        "of",
        len(rows),
        "rollouts. Five distinct initial task/seed pairs.",
    )
    return rows


def run(source, out, report_only):
    cfg = json.loads((source / "config.json").read_text())
    seed = cfg["seed"]
    if cfg["arm"] != "E5" or not (source / "DONE").is_file():
        raise ValueError("Expected completed E5 calibration fit")
    contract = dict(
        policy="adapter-only"
        if "adapter_sha256" in cfg["manifest"]
        else "frozen-no-hook",
        seed=seed,
        manifest=cfg["manifest"],
        resets=1,
    )
    if report_only:
        if json.loads((out / "baseline.json").read_text()) != contract:
            raise ValueError("Different baseline settings")
        return compare(source, out, seed)

    out.mkdir(parents=True, exist_ok=True)
    marker = out / "baseline.json"
    if marker.exists():
        if json.loads(marker.read_text()) != contract:
            raise ValueError("Different baseline settings")
    elif any(out.iterdir()):
        raise ValueError("Expected empty baseline directory")
    else:
        marker.write_text(json.dumps(contract, indent=2))
    replay(out, cfg)
    compare(source, out, seed)
    print("FROZEN BASELINE PASSED")


def replay(
    out, cfg, tasks="", weights=None, *, correction=None, resets=1, isolated=False
):
    seed = cfg["seed"]
    import zmq
    from vlu.eval.serve import Gr00tSimPolicyWrapper, NodePolicy, PolicyServer

    meta = cfg["manifest"]
    if not matches(meta):
        raise ValueError("Data or model changed since calibration")
    env = select_renderer()
    model, processor, mcfg = base(seed, weights)
    if not tasks and (
        len(mcfg["action"].delta_indices),
        model.action_head.action_horizon,
    ) != (
        meta["horizon"],
        meta["model_horizon"],
    ):
        raise ValueError("Action horizons changed")
    handle = None
    if correction is not None:
        if (correction.horizon, correction.total) != (
            len(mcfg["action"].delta_indices),
            model.action_head.action_horizon,
        ):
            raise ValueError("FT action horizons changed")
        handle = model.action_head.action_decoder.register_forward_hook(correction)
    node = NodePolicy(model, processor)
    if hasattr(correction, "prompt"):
        get_action = node._get_action

        def conditioned(observation, options=None):
            ((text,),) = observation["language"][node.language_key]
            correction.prompt(text)
            if hasattr(correction, "observe_state"):
                correction.observe_state(observation["state"])
            return get_action(observation, options)

        node._get_action = conditioned
    policy = Gr00tSimPolicyWrapper(node)
    token = secrets.token_hex(16)
    server = PolicyServer(policy=policy, host="127.0.0.1", port=0, api_token=token)

    def select(index, noise):
        if correction is not None:
            correction.begin(noise, model.action_head.num_inference_timesteps)
        torch.manual_seed(noise)
        return {}

    server.register_endpoint("select", select)
    port = server.socket.getsockopt_string(zmq.LAST_ENDPOINT).split(":")[-1]
    env.update(
        JOINT_TOKEN=token, JOINT_EXTRA="[]", JOINT_AUX_TASKS=tasks, JOINT_CURVE="0"
    )
    threading.Thread(target=server.run, daemon=True).start()
    cmd = [env["SIM_PY"], "-m", "joint.sim", str(out), port, str(resets), str(seed)]
    try:
        if isolated:
            from joint.evaluate import simulate

            simulate(cmd, env, True)
        else:
            subprocess.run(cmd, env=env, check=True)
    finally:
        if handle is not None:
            handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    run(args.source, args.source.parent / "frozen", args.report)
