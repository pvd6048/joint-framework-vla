"""Proxy distances to fixture body origins, independent of LIBERO success."""

import numpy as np


def positions(env):
    sim = env._env.sim
    model = sim.model._model
    data = sim.data._data
    points = {}
    for i in range(model.nbody):
        name = (model.body(i).name or "").lower()
        for key, alias in (
            ("bowl", "bowl"),
            ("cabinet", "wooden_cabinet"),
            ("stove", "stove"),
        ):
            if alias in name and name.endswith("_main"):
                points[key] = np.array(data.xpos[i], copy=True)
    return points


def measure(task, reset, port):
    from vlu.eval.libero_client import _worker, make_env, run_episode

    if task not in _worker:
        _worker[task] = make_env(task)
    env, states = _worker[task]
    samples = []

    class Tap:
        def __getattr__(self, key):
            return getattr(env, key)

        def observe(self):
            try:
                samples.append(positions(env))
            except (AttributeError, IndexError, TypeError):
                samples.append({})

        def _process_observation(self, raw):
            self.observe()
            return env._process_observation(raw)

        def step(self, actions):
            result = env.step(actions)
            self.observe()
            return result

    _worker[task] = (Tap(), states)
    try:
        result = run_episode((task, reset, port, False, None))
    finally:
        _worker[task] = (env, states)
    if samples and all("bowl" in s for s in samples):
        heights = [s["bowl"][2] for s in samples]
        last = samples[-1]
        result["bowl"] = {"lift_mm": float(1000 * (max(heights) - heights[0]))}
        for key in ("stove", "cabinet"):
            if key in last:
                result["bowl"][key + "_xy_mm"] = float(
                    1000 * np.linalg.norm(last[key][:2] - last["bowl"][:2])
                )
    else:
        print("BOWL METRICS UNAVAILABLE", task, reset, flush=True)
    return result
