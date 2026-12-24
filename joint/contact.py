"""Replay drawer-23527 commands and measure physics without policy inference."""

import json, os, random, sys, subprocess
from pathlib import Path
import numpy as np

# Named slide body, unnamed collision boxes. Coordinates in cabinet_middle local frame.
BOXES = [
    (-0.00278, -0.10161, 0.11041),
    (0.02916, -0.08348, 0.11041),
    (-0.03560, -0.08348, 0.11041),
]
MID = "wooden_cabinet_1_middle_level"


def geometry(m, joint=MID):
    import mujoco as mj

    body = m.joint(joint).bodyid[0]
    boxes = BOXES if joint == MID else [(x, y, 0.18393) for x, y, _ in BOXES]
    fingers = {}
    pads = {}
    handle = {}
    cabinet = {}
    for i in range(m.ngeom):
        g = m.geom(i)
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        name = g.name or ""
        b = m.body(m.geom_bodyid[i]).name or ""
        for j in (1, 2):
            if name.endswith(f"finger{j}_pad_collision"):
                pads[j] = i
                fingers[i] = j
            if name.endswith(f"finger{j}_collision"):
                fingers[i] = j
        if "wooden_cabinet" in b:
            cabinet[i] = b
        if m.geom_bodyid[i] == body and m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            for pos, label in zip(boxes, ["bar", "support1", "support2"]):
                if np.allclose(m.geom_pos[i], pos, atol=1e-5):
                    handle[i] = label
    if (
        len(handle) != 3
        or set(handle.values()) != {"bar", "support1", "support2"}
        or set(pads) != {1, 2}
    ):
        raise RuntimeError(
            f"Check collision geometry: {handle}, pads {pads}, body {body}"
        )
    return fingers, pads, handle, cabinet


class Sensor:
    def __init__(self, m, d, joint=MID):
        self.m, self.d = m, d
        self.fingers, self.pads, self.handle, self.cabinet = geometry(m, joint)
        self.samples = []
        self.step = 0

    def sample(self):
        import mujoco as mj

        m, d = self.m, self.d
        row = dict(step=self.step, time=float(d.time), contacts=[], finger_N=[0.0, 0.0])
        # Measure surface distances on collision geometries, separately from solver forces.
        if hasattr(mj, "mj_geomDistance"):
            row["pad_gap_mm"] = [
                1000
                * min(
                    mj.mj_geomDistance(m, d, self.pads[j], h, 2.0, None)
                    for h in self.handle
                )
                for j in (1, 2)
            ]
        bar = next(i for i, v in self.handle.items() if v == "bar")
        offset = (
            d.geom_xpos[self.pads[1]] + d.geom_xpos[self.pads[2]]
        ) / 2 - d.geom_xpos[bar]
        row["midpoint_mm"] = float(np.linalg.norm(offset) * 1000)
        for idx in range(d.ncon):
            c = d.contact[idx]
            a, b = int(c.geom1), int(c.geom2)
            if b in self.cabinet:
                a, b = b, a
            if a not in self.cabinet or b in self.cabinet:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(m, d, idx, force)
            if force[0] <= 0:
                continue
            name = m.geom(b).name or m.body(m.geom_bodyid[b]).name
            row["contacts"].append(
                dict(
                    cabinet=self.cabinet[a],
                    part=self.handle.get(a, "other"),
                    other=name,
                    normal_N=float(force[0]),
                )
            )
            if a in self.handle and b in self.fingers:
                row["finger_N"][self.fingers[b] - 1] += float(force[0])
        self.samples.append(row)


def summary(samples, trace):
    if not samples:
        raise ValueError("No simulation substeps recorded")
    closest = min(samples, key=lambda r: r["midpoint_mm"])
    counts = {}
    for r in samples:
        if any(r["finger_N"]):
            counts[r["step"]] = trace[r["step"]]["command"]["gripper"] < 0.5
    hits = [r for r in samples if min(r["finger_N"]) > 0]
    result = dict(
        substeps=len(samples),
        nearest_midpoint_mm=round(closest["midpoint_mm"], 2),
        nearest_step=closest["step"],
        finger_steps=len(counts),
        close_on_contact_steps=sum(counts.values()),
        bilateral_substeps=len(hits),
        peak_normal_N_by_finger=np.max([r["finger_N"] for r in samples], axis=0)
        .round(4)
        .tolist(),
        first_finger_step=min(counts, default=None),
    )
    if "pad_gap_mm" in closest:
        result["min_signed_pad_gap_mm"] = (
            np.min([r["pad_gap_mm"] for r in samples], axis=0).round(3).tolist()
        )
    pairs = {}
    for r in samples:
        for c in r["contacts"]:
            key = (c["cabinet"], c["part"], c["other"])
            pairs[key] = max(pairs.get(key, 0.0), c["normal_N"])
    result["peak_point_N"] = {" / ".join(k): round(v, 4) for k, v in pairs.items()}
    return result


def replay(src, out, label):
    from vlu.eval.libero_client import make_env, LIBERO_NOOP, RECIPE

    log = json.loads((src / f"{label}.json").read_text())
    trace = log["trace"]
    seed = log["result"]["noise"]
    random.seed(seed)
    np.random.seed(seed)
    env, states = make_env("A")
    try:
        env.reset()
        env._env.set_init_state(states[0])
        for _ in range(RECIPE.eval_wait_steps):
            raw, *_ = env._env.step(LIBERO_NOOP)
        sim = env._env.sim
        m, d = sim.model._model, sim.data._data
        sensor = Sensor(m, d)
        original = sim.step

        def tapped(*args, **kwargs):
            result = original(*args, **kwargs)
            sensor.sample()
            return result

        errors = []

        def compare(obs, item):
            state = item["state"]
            xyz = np.array([obs["state." + k][0] - state[k][0] for k in "xyz"])
            errors.append(
                [
                    float(np.linalg.norm(xyz)),
                    float(
                        np.max(
                            np.abs(np.array(obs["state.gripper"]) - state["gripper"])
                        )
                    ),
                    abs(float(d.joint(MID).qpos[0]) - item["slides"][MID]),
                ]
            )

        compare(env._process_observation(raw), trace[0])
        sim.step = tapped
        actions = []
        try:
            for item in trace[1:]:
                sensor.step = item["step"]
                before = len(sensor.samples)
                cmd = {
                    "action." + k: np.array([v], dtype=np.float32)
                    for k, v in item["command"].items()
                }
                obs, _, _, _, info = env.step(cmd)
                if len(sensor.samples) == before:
                    raise RuntimeError("Physics hook inactive")
                compare(obs, item)
                actions.append(
                    dict(
                        step=sensor.step,
                        gripper=item["command"]["gripper"],
                        gap_mm=float(1000 * np.ptp(obs["state.gripper"])),
                        middle_mm=float(1000 * d.joint(MID).qpos[0]),
                        success=bool(info["success"]),
                    )
                )
        finally:
            sim.step = original
        result = summary(sensor.samples, trace)
        err = 1000 * np.max(errors, axis=0)
        result.update(
            max_errors_mm=dict(zip(["xyz", "finger", "middle"], err.tolist())),
            matched_within_1mm=bool(max(err) <= 1),
            dt=float(m.opt.timestep),
            handle_ids=sensor.handle,
        )
        (out / f"{label}.json").write_text(
            json.dumps(
                dict(summary=result, steps=actions, samples=sensor.samples),
                allow_nan=False,
            )
        )
        print("CONTACT", label, json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:3])
    if len(sys.argv) > 3:
        replay(src, out, sys.argv[3])
    else:
        from joint.render import select_renderer

        env = select_renderer()
        for label in ("frozen", "n20"):
            subprocess.run(
                [
                    os.environ["SIM_PY"],
                    "-u",
                    "-m",
                    "joint.contact",
                    str(src),
                    str(out),
                    label,
                ],
                env=env,
                check=True,
            )
        print("CONTACT COMPLETE", out)
