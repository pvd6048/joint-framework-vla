"""Paired X4/X5 evaluation and matched A/D instrumentation."""

import os
import sys
from pathlib import Path

import numpy as np
import torch

from joint import xstudy as x
from joint.acquisition import pin, write
from joint.ft_ridge import TASKS, read, summarize
from joint.groot import checkpoint_digest, matches
from joint.paired_diag import study
from joint.run import load, save

SOURCE = "51a3602a3ca753e183ac11e7121f43a5c332a2dd"
KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def state(values):
    # Fixed physical scales. No global normalization over deletable goals.
    v = np.concatenate(
        [np.asarray(values[k], dtype=np.float32).reshape(-1) for k in KEYS]
    )
    if v.shape != (8,) or not np.isfinite(v).all():
        raise ValueError(f"Expected XYZ, rotation and two fingers, got {v.shape}")
    return torch.from_numpy(v) / torch.tensor(
        [0.5] * 3 + [np.pi] * 3 + [0.04] * 2, dtype=torch.float32
    )


def projection(width):
    return torch.randn(8, width, generator=torch.Generator().manual_seed(518)) / 8**0.5


def augment(z, h, p, matrix):
    p = p.expand(*h.shape[:-1], 8)
    return torch.cat((z, p, h * (p @ matrix)), -1)


def prepare(out, folder, meta):
    from vlu.data import load_demos
    from vlu.model import gr00t_config, modality_configs

    cfg = modality_configs(gr00t_config())
    if list(cfg["state"].delta_indices) != [0]:
        raise ValueError("Expected current proprioception")
    save(projection(meta["width"]), out / "matrix.pt")
    for k in TASKS:
        dest = out / f"state-{k}.pt"
        if dest.exists():
            continue
        demos = load_demos(cfg, (k,))[k]
        parts = []
        for test in (False, True):
            d = x.rows(folder, meta, k, test)
            frames = d["frames"]
            if not torch.equal(
                frames[:, 0].repeat_interleave(meta["horizon"]), d["demo"]
            ):
                raise ValueError("Cached frame IDs changed")
            data = []
            for j, i in frames.tolist():
                df = demos.episodes[j]
                data.append(state({key: df["state." + key].iloc[i] for key in KEYS}))
            parts.append(torch.stack(data))
        save(parts, dest)
        print("STATE", k, [len(q) for q in parts], flush=True)
        del df, demos


class Proprio(x.Routed):
    def observe_state(self, values):
        self.p = state(values).to(self.w.device)

    def mapped(self, h):
        return augment(x.features(h, self.code), h, self.p, self.matrix)


def main(root, arm, phase):
    from joint.frozen import replay

    if arm not in ("X4", "X5", "drawer") or os.getenv("JOINT_ADAPTER"):
        raise ValueError(arm)
    drawer = arm == "drawer"
    target = drawer and phase == "target"
    if phase not in (
        ("X4", "target") if drawer else (("fit", "eval") if arm == "X5" else ("eval",))
    ):
        raise ValueError(phase)
    src = root.parent / f"xstudy-{SOURCE[:10]}"
    base = src / "X4"
    cfg = read(base / "config.json")
    weights, meta, _ = study(root.parent, "target" if target else "FT0")
    if (
        not matches(meta)
        or cfg["revision"] != SOURCE
        or cfg["arm"] != "X4"
        or cfg["sha256"] != meta["ft_sha256"]
        or cfg["selection"] != meta["selection"]
        or cfg["steps"] != 4
        or cfg["lam"] != 1
    ):
        raise ValueError("Unmatched source")
    out = root / arm / phase if drawer else root / arm
    out.mkdir(parents=True, exist_ok=True)
    group, n, start = ("AD", 3, 0) if drawer else (TASKS, 10, 3)
    pin(
        out / "plan.json",
        {
            "revision": os.environ["EXT_REV"],
            "source": SOURCE,
            "arm": arm,
            "model": checkpoint_digest(weights) if target else meta["ft_sha256"],
            "group": group,
            "count": n,
            "start": start,
            "control": target,
            "codes": checkpoint_digest(base / "codes.pt"),
            "x4": checkpoint_digest(base / "fit.pt"),
        },
    )
    if phase == "fit":
        save(load(base / "codes.pt"), out / "codes.pt")
        prepare(out, src / "timed", meta)
        x.fit(out, src / "timed", meta, arm, read(weights.parent / "baseline.json"))
        return
    hook = None
    if not target:
        folder = out if arm == "X5" else base

        def gpu(name):
            return {k: v.float().cuda() for k, v in load(folder / name).items()}

        cls = Proprio if arm == "X5" else x.Routed
        hook = cls(
            "X5" if arm == "X5" else "X4", gpu("fit.pt"), gpu("codes.pt"), meta, out
        )
        if arm == "X5":
            hook.matrix = load(out / "matrix.pt").cuda()
            hook.net = hook.mapped
        for k in group:
            for i in range(start, start + n):
                if not (out / f"energy-{ord(k) * 100 + i}.json").exists():
                    (out / "rollouts" / f"ft-{k}-{i:02}.json").unlink(missing_ok=True)
    os.environ["JOINT_RESET_START"] = str(start)
    if drawer:
        os.environ["JOINT_DRAWER_PROBE"] = "1"
    replay(
        out,
        {"seed": 0, "manifest": meta},
        TASKS,
        weights,
        correction=hook,
        resets=n,
        isolated=True,
    )
    if hook:
        hook.flush()
    if drawer:
        metrics = {
            f"{k}-{i}": read(out / f"contact-{k}-{i}.json")["summary"]
            for k in group
            for i in range(n)
        }
        write(out / "contacts.json", metrics)
    summarize(out, n, hook is not None, group, start=start)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
