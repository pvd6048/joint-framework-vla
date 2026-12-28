"""X6 host-memory controls. Keep original per-task episode numbers and frame order."""

import os
import resource
import tempfile

import numpy as np
import torch


def peak(stage):
    # Linux Slurm nodes report ru_maxrss in KiB.
    print(
        "HOST PEAK",
        stage,
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
        "GiB",
        flush=True,
    )


def backed(frames, folder):
    """An unlinked per-camera file lives only as long as its numpy views."""
    with tempfile.TemporaryFile(dir=folder) as f:
        frames.tofile(f)
        f.flush()
        # Private mapping permits in-place augmentation without writing the cache.
        return np.memmap(f, dtype=frames.dtype, mode="c", shape=frames.shape)


def selected(loader, positions, horizon, ids):
    """Keep only training episodes, with metadata-only lengths for split validation."""
    keep = set(ids)
    if not keep or len(keep) != len(ids) or not keep <= set(range(len(positions))):
        raise ValueError("Invalid training episode IDs")
    episodes = {}
    index = []
    for e, pos in enumerate(positions):
        length = loader.episodes_metadata[pos]["length"]
        if e in keep:
            episodes[e] = loader[pos]
            if len(episodes[e]) != length:
                raise ValueError(f"Unexpected episode length at {pos}")
        index.extend((e, i) for i in range(length - horizon + 1))
    from types import SimpleNamespace

    return SimpleNamespace(index=index, episodes=episodes)


def resume_state(path):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    # AdamW keeps CPU step counters. Clone them so they cannot pin the
    # entire mapping after the model and moments have moved to CUDA.
    for row in state["optimizer"]["state"].values():
        if torch.is_tensor(row.get("step")):
            row["step"] = row["step"].clone()
    return state


def load_training(cfg, tasks, plan):
    from unittest.mock import patch

    from gr00t.data.dataset import lerobot_episode_loader

    from vlu.config import VIDEO_BACKEND
    from vlu.data import _frames_pyav, demo_source

    if VIDEO_BACKEND != "pyav":
        raise ValueError("X6 medium expects the original pyav backend")
    folder = os.environ["X6_FRAME_DIR"]

    def decode(*args, **kwargs):
        return backed(_frames_pyav(*args, **kwargs), folder)

    demos = {}
    for k in tasks:
        loader, positions = demo_source(cfg, k)
        with patch.object(lerobot_episode_loader, "get_frames_by_indices", decode):
            d = selected(
                loader,
                positions,
                len(cfg["action"].delta_indices),
                plan["selection"][k],
            )
        demos[k] = d
        print(
            "TRAIN DATA",
            k,
            len(d.episodes),
            "of",
            len(positions),
            "episodes",
            flush=True,
        )
        peak(k)
    return demos
