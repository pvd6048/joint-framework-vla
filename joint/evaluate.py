"""One model per arm. Switch heads and reseed the flow generator for every reset."""

import json
import secrets
import subprocess
import sys
import threading
from pathlib import Path

import torch

from joint.groot import Correction, base, matches
from joint.heads import build
from joint.mathops import STREAM
from joint.render import select_renderer
from joint.run import load


def simulate(cmd, env, isolated):
    if not isolated:
        subprocess.run(cmd, env=env, check=True)
        return
    # One LIBERO environment per process. Try the failed scene first.
    failed = []
    tasks = "FGHIJ" if env.get("JOINT_AUX_TASKS") == "FGHIJ" else "BACDE"
    if env.get("JOINT_MECH_GROUP") == "BE":
        tasks = "BE"
    for task in "AD" if env.get("JOINT_DRAWER_PROBE") == "1" else tasks:
        print("SIM TASK", task, flush=True)
        retries = 3 if env.get("JOINT_X67_RETRY") == "1" else 0
        for attempt in range(retries + 1):
            try:
                subprocess.run([*cmd, task], env=env, check=True)
                break
            except subprocess.CalledProcessError as exc:
                print("SIM FAILED", task, exc.returncode, flush=True)
                if attempt == retries:
                    if retries:
                        raise
                    failed.append(task)
                else:
                    print("SIM RETRY", task, attempt + 1, flush=True)
    if failed:
        raise RuntimeError(f"Incomplete simulator tasks {failed}")


def evaluate(out, resets, curve=None, destination=None):
    import zmq

    from vlu.eval.serve import Gr00tSimPolicyWrapper, NodePolicy, PolicyServer

    if not (out / "DONE").exists():
        raise RuntimeError("Fit or deletion checks incomplete")
    cfg = json.loads((out / "config.json").read_text())
    meta = cfg["manifest"]
    if not matches(meta):
        raise ValueError("Data or model changed")
    env = select_renderer()
    model, processor, mcfg = base(cfg["seed"])
    if (len(mcfg["action"].delta_indices), model.action_head.action_horizon) != (
        meta["horizon"],
        meta["model_horizon"],
    ):
        raise ValueError("Action horizons differ from cached features")
    policy = Gr00tSimPolicyWrapper(NodePolicy(model, processor))
    net = build(meta, cfg["p"])
    net.load_state_dict(load(out / "projection.pt"))
    heads = [load(out / f"head{i}.pt")["w"].float().cuda() for i in range(len(STREAM))]
    extra_path = out / "extra.pt" if curve is None else curve / "curve.pt"
    extra = (
        {k: v.float().cuda() for k, v in load(extra_path).items()}
        if extra_path.exists()
        else {}
    )
    if curve is not None:
        from joint.acquisition import BUDGETS, STAGES

        if set(extra) != {f"n{n}-{k}" for n in BUDGETS for k in STAGES}:
            raise ValueError("Incomplete acquisition heads")
        out = curve
    if destination is not None:
        if curve is not None or extra:
            raise ValueError("Expected standard stream")
        out = destination
    from joint.fusion import Fusion

    blocks = meta.get("selection", {}).get("blocks")
    fusion = (
        Fusion(model, blocks, raw_decoder=meta.get("fusion_arm") == "H3")
        if blocks
        else None
    )
    hook = Correction(
        net.eval().cuda(), meta["horizon"], heads[0], meta["model_horizon"], fusion
    )
    handle = model.action_head.action_decoder.register_forward_hook(hook)
    token = secrets.token_hex(16)
    server = PolicyServer(policy=policy, host="127.0.0.1", port=0, api_token=token)

    def select(index, noise):
        hook.w = extra[index] if isinstance(index, str) else heads[index]
        torch.manual_seed(noise)
        return {}

    server.register_endpoint("select", select)
    port = server.socket.getsockopt_string(zmq.LAST_ENDPOINT).split(":")[-1]
    env.update(
        JOINT_TOKEN=token,
        JOINT_EXTRA=json.dumps(list(extra)),
        JOINT_CURVE="1" if curve is not None else "0",
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        simulate(
            [
                env["SIM_PY"],
                "-m",
                "joint.sim",
                str(out),
                port,
                str(resets),
                str(cfg["seed"]),
            ],
            env=env,
            isolated=destination is not None,
        )
        if hook.calls == 0 and not list((out / "rollouts").glob("*.json")):
            raise RuntimeError("No rollout output")
        print("Decoder calls in this invocation:", hook.calls)
    finally:
        handle.remove()
        if fusion:
            fusion.close()


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), int(sys.argv[2]))
