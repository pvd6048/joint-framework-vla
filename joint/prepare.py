"""Build a private metadata view with normalization from auxiliary support demos."""

import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

from gr00t.data import stats
from gr00t.data.types import EmbodimentTag

from vlu.config import EMBODIMENT
from vlu.tasks import GOAL_TASK_NAMES

name = "libero_goal_no_noops_1.0.0_lerobot"
src = Path(os.environ["VLU_DATA_DIR"]).resolve() / name
dst = Path(os.environ["VLU_STORE"]).resolve() / "joint_data" / name
if src == dst:
    raise RuntimeError("Source must be the original data folder")
dst.mkdir(parents=True, exist_ok=True)
if (dst / "READY").exists():
    raise RuntimeError("Already prepared. Use a fresh store for changed data.")
shutil.copytree(src / "meta", dst / "meta", dirs_exist_ok=True)
for folder in ("data", "videos"):
    if not (dst / folder).exists():
        (dst / folder).symlink_to(src / folder, target_is_directory=True)
for f in ("stats.json", "relative_stats.json"):
    (dst / "meta" / f).unlink(missing_ok=True)
episodes = [
    json.loads(line) for line in (dst / "meta/episodes.jsonl").read_text().splitlines()
]
allowed = set()
for task in GOAL_TASK_NAMES[5:]:
    ids = [
        i
        for i, e in enumerate(episodes)
        if e["tasks"][0].strip().lower() == task.replace("_", " ")
    ]
    if len(ids) < 2 or any(episodes[i]["episode_index"] != i for i in ids):
        raise ValueError(task)
    allowed.update(ids[: (len(ids) + 1) // 2])
original = stats.calculate_dataset_statistics
relative = stats.RelativeActionLoader.load_relative_actions


def filtered(paths, features):
    paths = [p for p in paths if int(p.stem.split("_")[-1]) in allowed]
    if len(paths) != len(allowed):
        raise ValueError("Missing auxiliary parquet")
    return original(paths, features)


def auxiliary(self, i):
    return relative(self, i) if i in allowed else []


with (
    patch.object(stats, "calculate_dataset_statistics", filtered),
    patch.object(stats.RelativeActionLoader, "load_relative_actions", auxiliary),
):
    stats.generate_stats(dst)
    stats.generate_rel_stats(dst, EmbodimentTag(EMBODIMENT))
(dst / "READY").write_text(json.dumps(sorted(allowed)))
