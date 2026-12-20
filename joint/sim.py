"""Runs only in the LIBERO Python environment."""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from gr00t.policy.server_client import PolicyClient

from vlu.eval.libero_client import _worker, run_episode

out = Path(sys.argv[1])
port, resets, seed = map(int, sys.argv[2:])
if not 1 <= resets <= 50:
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
    from vlu.tasks import TASKS, GOAL_TASK_NAMES

    if aux_tasks not in ("F", "FGHIJ", "ABCDE"):
        raise ValueError(aux_tasks)
    TASKS.update(dict(zip("FGHIJ", GOAL_TASK_NAMES[5:])))
    schedule = [("ft" if aux_tasks == "ABCDE" else "aux", aux_tasks)]
for i, seen in schedule:
    for task in seen:
        for reset in range(resets):
            file = folder / f"{i}-{task}-{reset:02}.json"
            if file.exists():
                continue
            noise = seed * 10000 + 100 * ord(task) + reset
            np.random.seed(noise)
            random.seed(noise)
            client.call_endpoint("select", dict(index=i, noise=noise))
            result = run_episode((task, reset, port, False, None))
            result.update(checkpoint=i, noise=noise, success=bool(result["success"]))
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(file)
        print(i, task, "finished", flush=True)
