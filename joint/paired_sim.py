"""One isolated bowl-on-stove replay."""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import zmq
from gr00t.policy.server_client import PolicyClient

from joint.drawer_sim import Recorder
from vlu.eval.libero_client import _worker, make_env, run_episode

folder, port, arm, index = sys.argv[1:]
reset = int(index)
noise = 6600 + reset
path = Path(folder) / f"{arm}-{reset}"
client = PolicyClient(
    host="127.0.0.1", port=int(port), api_token=os.environ["JOINT_TOKEN"]
)
client.socket.setsockopt(zmq.RCVTIMEO, 180000)
random.seed(noise)
np.random.seed(noise)
client.call_endpoint("select", {"index": "ft", "noise": noise})
env, states = make_env("B")
try:
    rec = Recorder(env)
    _worker.update(client=client, B=(rec, states))
    row = run_episode(("B", reset, int(port), False, None))
    row.update(success=bool(row["success"]), noise=noise, arm=arm)
    np.save(path.with_suffix(".npy"), np.stack(rec.frames))
    path.with_suffix(".json").write_text(json.dumps(row))
    path.with_suffix(".trace.json").write_text(json.dumps(rec.rows, allow_nan=False))
    print("VIDEO", row)
finally:
    env.close()
