"""Runs only in the LIBERO Python environment."""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from gr00t.policy.server_client import PolicyClient

from vlu.eval.libero_client import _worker, run_episode
from vlu.eval.sim_trace import sim_progress

out = Path(sys.argv[1])
port, resets, seed = map(int, sys.argv[2:5])
only = sys.argv[5] if len(sys.argv) == 6 else None
allowed = "FGHIJ" if os.getenv("JOINT_AUX_TASKS") == "FGHIJ" else "ABCDE"
if os.getenv("JOINT_AUX_TASKS") == "K":
    allowed = "K"
if len(sys.argv) not in (5, 6) or (only is not None and only not in set(allowed)):
    raise ValueError("Invalid simulator task")
start = int(os.getenv("JOINT_RESET_START", "0"))
if start < 0 or not 1 <= resets <= 50 - start:
    raise ValueError("Expected 1 to 50 resets")
client = PolicyClient(host="127.0.0.1", port=port, api_token=os.environ["JOINT_TOKEN"])
client.socket.setsockopt(__import__("zmq").RCVTIMEO, 180000)
_worker["client"] = client
folder = out / "rollouts"
folder.mkdir(exist_ok=True)
schedule = list(enumerate(["ABC", "ABC", "ABCD", "ABCDE", "ABCDE"]))
if os.environ.get("JOINT_CURVE") == "1":
    schedule = []
schedule.extend(
    (label, label.split("-")[-1])
    for label in json.loads(os.environ.get("JOINT_EXTRA", "[]"))
)
aux_tasks = os.getenv("JOINT_AUX_TASKS")
if aux_tasks:
    from vlu.tasks import GOAL_TASK_NAMES, TASKS

    if aux_tasks not in ("F", "FGHIJ", "ABCDE", "K"):
        raise ValueError(aux_tasks)
    TASKS.update(dict(zip("FGHIJ", GOAL_TASK_NAMES[5:])))
    if aux_tasks == "K":
        from joint.bottom_data import TEXT

        TASKS["K"] = TEXT.replace(" ", "_")
    schedule = [("ft" if aux_tasks == "ABCDE" else "aux", aux_tasks)]
for i, seen in schedule:
    for task in seen:
        if only is not None and task != only:
            continue
        for reset in range(start, start + resets):
            file = folder / f"{i}-{task}-{reset:02}.json"
            if file.exists():
                continue
            noise = seed * 10000 + 100 * ord(task) + reset
            np.random.seed(noise)
            random.seed(noise)
            sim_progress(f"select {task} reset {reset}")
            client.call_endpoint("select", {"index": i, "noise": noise})
            if os.getenv("JOINT_DRAWER_PROBE") == "1":
                from joint.drawer_probe import measure

                result = measure(out, task, reset, port)
            elif os.getenv("JOINT_MECH_GROUP") == "BE":
                from joint.bowl_probe import measure

                result = measure(task, reset, port)
            else:
                result = run_episode((task, reset, port, False, None))
            result.update(checkpoint=i, noise=noise, success=bool(result["success"]))
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(file)
            sim_progress(f"saved {file.name} success={result['success']}")
        print(i, task, "finished", flush=True)

if only in _worker:
    _worker[only][0].close()
