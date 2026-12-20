"""Record the standard LIBERO rollout via observation taps in the simulator process."""

import json
import os
from pathlib import Path
import random
import sys
import numpy as np

KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


class Recorder:
    def __init__(self, env):
        self.env = env
        self._env = env._env
        self.frames = []
        self.rows = []

    def reset(self):
        return self.env.reset()

    def observe(self, obs, cmd=None):
        self.frames.append(
            np.stack([obs["video.image"], obs["video.wrist_image"]]).copy()
        )
        state = {k: np.asarray(obs["state." + k]).reshape(-1).tolist() for k in KEYS}
        row = dict(step=len(self.rows), state=state, command=cmd)
        # Optional raw slide-joint positions, with names from the loaded scene.
        sim = getattr(self._env, "sim", None)
        if sim is not None:
            row["slides"] = {
                str(name): float(sim.data.qpos[sim.model.jnt_qposadr[i]])
                for i, name in enumerate(getattr(sim.model, "joint_names", ()))
                if sim.model.jnt_type[i] == 2
            }
        self.rows.append(row)

    def _process_observation(self, raw):
        obs = self.env._process_observation(raw)
        self.observe(obs)
        return obs

    def step(self, actions):
        cmd = {k: float(np.asarray(actions["action." + k]).item()) for k in KEYS}
        result = self.env.step(actions)
        self.observe(result[0], cmd)
        return result


def main(out, port, label, noise):
    import zmq
    from gr00t.policy.server_client import PolicyClient
    from vlu.eval.libero_client import _worker, make_env, run_episode

    client = PolicyClient(
        host="127.0.0.1", port=port, api_token=os.environ["JOINT_TOKEN"]
    )
    client.socket.setsockopt(zmq.RCVTIMEO, 180000)
    random.seed(noise)
    np.random.seed(noise)
    client.call_endpoint("select", dict(index=label, noise=noise))
    env, states = make_env("A")
    rec = Recorder(env)
    _worker.update(client=client, A=(rec, states))
    try:
        result = run_episode(("A", 0, port, False, None))
        result.update(success=bool(result["success"]), noise=noise, policy=label)
        if len(rec.frames) != result["steps"] + 1:
            raise ValueError("Frame count mismatch")
        np.save(out / (label + ".npy"), np.stack(rec.frames))
        (out / (label + ".json")).write_text(
            json.dumps(dict(result=result, trace=rec.rows), allow_nan=False)
        )
        print("RECORDED", result, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
