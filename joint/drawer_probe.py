"""Physics-only measurements inside the standard LIBERO client."""

import json

import numpy as np

from joint.contact import MID, Sensor, summary
from joint.drawer_sim import Recorder

JOINTS = {"A": MID, "D": "wooden_cabinet_1_top_level"}


class Instrument(Recorder):
    def __init__(self, env, key):
        super().__init__(env)
        self.key = key

    def observe(self, obs, cmd=None):
        sim = self._env.sim
        if cmd is None:
            self.sensor = Sensor(sim.model._model, sim.data._data, self.key)
            self.origin = float(self.sensor.d.joint(self.key).qpos[0])
        opened = 1000 * (self.origin - float(self.sensor.d.joint(self.key).qpos[0]))
        self.rows.append(
            {
                "step": len(self.rows),
                "command": cmd,
                "opening_mm": opened,
                "finger_gap_mm": float(1000 * np.ptp(obs["state.gripper"])),
                "xyz": [float(np.asarray(obs["state." + k]).item()) for k in "xyz"],
            }
        )

    def step(self, actions):
        sim = self._env.sim
        original = sim.step
        self.sensor.step = len(self.rows)
        prev = len(self.sensor.samples)

        def tap(*args, **kw):
            result = original(*args, **kw)
            self.sensor.sample()
            return result

        sim.step = tap
        try:
            result = super().step(actions)
            if len(self.sensor.samples) == prev:
                raise RuntimeError("No physics samples")
            return result
        finally:
            sim.step = original


def measure(out, task, reset, port):
    from vlu.eval.libero_client import _worker, make_env, run_episode

    if task not in _worker:
        _worker[task] = make_env(task)
    env, states = _worker[task]
    rec = Instrument(env, JOINTS[task])
    _worker[task] = (rec, states)
    try:
        result = run_episode((task, reset, port, False, None))
    finally:
        _worker[task] = (env, states)
    metrics = summary(rec.sensor.samples, rec.rows)
    metrics.update(
        success=bool(result["success"]),
        steps=result["steps"],
        peak_open_mm=max(r["opening_mm"] for r in rec.rows),
        final_open_mm=rec.rows[-1]["opening_mm"],
        first_close=next(
            (r["step"] for r in rec.rows[1:] if r["command"]["gripper"] < 0.5), None
        ),
    )
    path = out / f"contact-{task}-{reset}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"summary": metrics, "trace": rec.rows, "physics": rec.sensor.samples},
            allow_nan=False,
        )
    )
    tmp.replace(path)
    print("CONTACT", task, reset, metrics, flush=True)
    return result
