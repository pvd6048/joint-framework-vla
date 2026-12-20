"""Open-loop LIBERO drawer check using demonstration commands and reset 0."""

import os
from pathlib import Path
import subprocess
import sys
import json
import numpy as np

KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def export_demo(root):
    from vlu.data import load_demos
    from vlu.model import gr00t_config, modality_configs
    from joint.render import select_renderer

    demo = load_demos(modality_configs(gr00t_config()), ("A",))["A"].episodes[0]

    def columns(prefix, keys):
        return np.column_stack(
            [
                np.asarray(demo[prefix + "." + k].tolist(), dtype=np.float32).reshape(
                    len(demo), -1
                )
                for k in keys
            ]
        )

    actions = columns("action", KEYS)
    xyz = columns("state", "xyz")
    if (
        actions.shape != (len(demo), 7)
        or xyz.shape != (len(demo), 3)
        or not np.isfinite(actions).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid drawer demo")
    np.savez(root / "demo.npz", actions=actions, xyz=xyz)
    subprocess.run(
        [os.environ["SIM_PY"], "-m", "joint.expert", str(root), "simulate"],
        check=True,
        env=select_renderer(),
    )


def execute(env, actions, xyz, obs, limit):
    errors = []
    success = False
    for i, cmd in enumerate(actions[:limit]):
        position = np.array([np.asarray(obs["state." + k]).item() for k in "xyz"])
        errors.append(float(np.linalg.norm(position - xyz[i]) * 1000))
        obs, _, _, _, info = env.step(
            {"action." + k: np.array([x], dtype=np.float32) for k, x in zip(KEYS, cmd)}
        )
        success = bool(info["success"])
        if success:
            break
    return dict(
        task="A",
        demo=0,
        reset=0,
        matched_scene_verified=False,
        steps=len(errors),
        available=len(actions),
        success=success,
        initial_xyz_mm=errors[0],
        mean_xyz_mm=float(np.mean(errors)),
        gripper_range=[float(actions[:, 6].min()), float(actions[:, 6].max())],
    )


def simulate(root):
    from vlu.eval.libero_client import make_env, LIBERO_NOOP, RECIPE

    data = np.load(root / "demo.npz")
    env, states = make_env("A")
    try:
        env.reset()
        env._env.set_init_state(states[0])
        for _ in range(RECIPE.eval_wait_steps):
            raw, _, _, _ = env._env.step(LIBERO_NOOP)
        result = execute(
            env,
            data["actions"],
            data["xyz"],
            env._process_observation(raw),
            RECIPE.eval_max_steps,
        )
        (root / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print("EXPERT REPLAY", result)
    finally:
        env.close()


if __name__ == "__main__":
    (simulate if len(sys.argv) > 2 else export_demo)(Path(sys.argv[1]))
