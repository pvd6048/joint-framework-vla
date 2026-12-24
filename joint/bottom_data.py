"""Stage the LIBERO-90 bottom-drawer subset on the login node, before offline jobs."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "IPEC-COMMUNITY/libero_90_no_noops_lerobot"
REV = "70696aef03def70c17917f43c5e79276b7e5fbe7"
TEXT = "open the bottom drawer of the cabinet"
IDS = list(range(3826, 3872))


def select(episodes, tasks):
    selected = [e for e in episodes if e["tasks"] == [TEXT]]
    if (
        [e["episode_index"] for e in selected] != IDS
        or any(e["length"] < 16 for e in selected)
        or [t["task_index"] for t in tasks if t["task"] == TEXT] != [72]
    ):
        raise ValueError("Expected exactly the pinned bottom-drawer demonstrations")
    return selected


def paths():
    for i in IDS:
        yield f"data/chunk-003/episode_{i:06d}.parquet"
        for view in ("image", "wrist_image"):
            yield f"videos/chunk-003/observation.images.{view}/episode_{i:06d}.mp4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(dst, goal):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    raw = dst / "source"
    meta = dst / "meta"
    meta.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        return Path(
            hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                revision=REV,
                filename=name,
                local_dir=raw,
            )
        )

    def lines(name):
        return [
            json.loads(s)
            for s in fetch("meta/" + name + ".jsonl").read_text().splitlines()
        ]

    episodes = select(lines("episodes"), lines("tasks"))
    info = json.loads(fetch("meta/info.json").read_text())
    if info["fps"] != 20 or info["chunks_size"] != 1000:
        raise ValueError("Unexpected timebase or file layout")
    print("Downloading 46 bottom-drawer episodes and both camera views", flush=True)
    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(fetch, paths()))
    for e, path in zip(episodes, files[::3], strict=True):
        table = pq.read_table(
            path, columns=["task_index", "episode_index", "observation.state", "action"]
        )
        if (
            len(table) != e["length"]
            or set(table["task_index"].to_pylist()) != {72}
            or set(table["episode_index"].to_pylist()) != {e["episode_index"]}
            or any(len(r) != 8 for r in table["observation.state"].to_pylist())
            or any(len(r) != 7 for r in table["action"].to_pylist())
        ):
            raise ValueError(path)
    for folder in ("data", "videos"):
        if not (dst / folder).exists():
            (dst / folder).symlink_to(raw / folder, target_is_directory=True)
    # Preserve the original global episode IDs for the LeRobot v2.1 paths.
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in episodes)
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 72, "task": TEXT}) + "\n"
    )
    for name in ("modality.json", "stats.json", "relative_stats.json"):
        f = goal / "meta" / name
        if name != "relative_stats.json" or f.exists():
            (meta / name).write_bytes(f.read_bytes())
    files = [*paths(), *sorted("meta/" + f.name for f in meta.glob("*.json*"))]
    record = {
        "repo": REPO,
        "revision": REV,
        "ids": IDS,
        "sha256": {p: digest(dst / p) for p in files},
    }
    tmp = dst / "ready.tmp"
    tmp.write_text(json.dumps(record, sort_keys=True))
    tmp.replace(dst / "ready.json")
    print("K READY", TEXT, flush=True)


if __name__ == "__main__":
    from vlu.config import GOAL_DATASET

    stage(Path(os.environ["K_DATA"]), GOAL_DATASET)
