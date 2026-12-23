"""Reconstruct matched simulator observations without reusing compressed video."""

import json
import random
import sys
from pathlib import Path

import numpy as np

PHASES = ("start", "pre_close", "post_close", "transport_window")
KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def indices(rows):
    close = next(r["step"] for r in rows[1:] if r["command"]["gripper"] < 0.5)
    steps = [0, close - 2, close + 12, close + 28]
    if steps[1] <= 0 or steps[-1] >= len(rows):
        raise ValueError("Insufficient trajectory around closure")
    return dict(zip(steps, PHASES))


def main(out, source, reset):
    from vlu.config import RECIPE
    from vlu.eval.libero_client import LIBERO_NOOP, make_env, to_policy_obs

    original = out.parent / "paired-video-23996"
    key = f"{source}-{reset}"
    rows = json.loads((original / f"{key}.trace.json").read_text())
    result = json.loads((original / f"{key}.json").read_text())
    if (
        result["arm"],
        result["task"],
        result["init_index"],
        result["noise"],
        result["steps"],
    ) != (source, "B", reset, 6600 + reset, len(rows) - 1):
        raise ValueError("Unexpected replay provenance")
    steps = indices(rows)
    random.seed(6600 + reset)
    np.random.seed(6600 + reset)
    env, states = make_env("B")
    errors = []
    try:
        env.reset()
        env._env.set_init_state(states[reset])
        for _ in range(RECIPE.eval_wait_steps):
            raw, *_ = env._env.step(LIBERO_NOOP)
        obs = env._process_observation(raw)
        for i, r in enumerate(rows[: max(steps) + 1]):
            if i != r["step"]:
                raise ValueError("Noncontiguous trace")
            if i:
                obs, *_ = env.step(
                    {
                        "action." + k: np.array([v], np.float32)
                        for k, v in r["command"].items()
                    }
                )
            err = np.array(
                [
                    np.max(np.abs(np.asarray(obs["state." + k]) - r["state"][k]))
                    for k in KEYS
                ]
            )
            errors.append(err)
            if not np.isfinite(err).all() or np.any(err > 0.001):
                raise ValueError(f"Replay drift {key} step {i}: {err}")
            if i in steps:
                snapshot = to_policy_obs(obs)
                snapshot = {
                    k: v
                    for k, v in snapshot.items()
                    if k.startswith(("state.", "video."))
                }
                if len([k for k in snapshot if k.startswith("video.")]) != 2:
                    raise ValueError("Camera layout")
                np.savez(out / f"{key}-{steps[i]}.npz", **snapshot)
        audit = {
            "steps": steps,
            "max_abs_error_by_channel": np.max(errors, axis=0).tolist(),
            "original": result,
        }
        (out / f"{key}.json").write_text(json.dumps(audit, indent=2))
        print("REPLAY", key, audit)
    finally:
        env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
