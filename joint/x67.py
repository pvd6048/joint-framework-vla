"""Replay each F-J few-shot experiment with the F-K model and its own cached features."""

import os
import sys
from pathlib import Path

import torch

from joint import x7
from joint.extended import projection
from joint.ft_ridge import read
from joint.groot import checkpoint_digest, matches
from joint.run import load

BOTTOM = "4d3e351e76e04563636ee453bcb829617e1f1834"
PREVIOUS = "f06dfe85ac5a532b9c52443dd09c744b5ecb551f"


class RetryContext(x7.Context):
    def begin(self, noise, n):
        # A simulator reset can die before requesting even one action. Only
        # discard this empty measurement on an exact replay of the same seed.
        if (
            hasattr(self, "energy")
            and self.calls == 0
            and self.noise == noise
            and n == 4
        ):
            del self.energy
        super().begin(noise, n)


def verify(plan, meta, split, prior, n, sha):
    if (
        plan["revision"] != BOTTOM
        or plan["tasks"] != "FGHIJK"
        or plan["steps"] != 10000
        or meta["ft_sha256"] != sha
        or meta["selection"] != split
        or meta["seed"] != 0
        or (meta["horizon"], meta["dims"]) != (16, 7)
    ):
        raise ValueError("X6 model or cache mismatch")
    if (
        prior["revision"] != PREVIOUS
        or prior["shots"] != n
        or prior["ridge_lambda"] != 1
        or any(
            prior["support"][k] != x7.support(split, k, n)
            or prior["test"][k] != split["test"][k]
            for k in x7.TASKS
        )
    ):
        raise ValueError("Different support or held-out episodes from X7")


def main(root, n):
    base = root.parent / f"bottom-{BOTTOM[:10]}"
    ref = root.parent / f"x7-{PREVIOUS[:10]}" / f"n{n}"
    src = base / "X5"
    weights = base / "weights.safetensors"
    meta = load(base / "cache/manifest.pt")
    sha = read(base / "checkpoint.json")["sha256"]
    verify(
        read(base / "plan.json"),
        meta,
        read(base / "target_split.json"),
        read(ref / "plan.json"),
        n,
        sha,
    )
    if (
        os.getenv("JOINT_ADAPTER")
        or not matches(meta)
        or checkpoint_digest(weights) != sha
        or not torch.equal(load(src / "matrix.pt"), projection(meta["width"]))
    ):
        raise ValueError("Unexpected X6 weights, data or projection")
    source = {
        "revision": BOTTOM,
        "model": sha,
        "codes": checkpoint_digest(src / "codes.pt"),
        "reference_revision": PREVIOUS,
    }
    os.environ["JOINT_X67_RETRY"] = "1"
    print("X6 CHECKPOINT", sha, "MATCHED X7", n, flush=True)
    x7.run(
        root,
        n,
        src,
        base / "timed",
        weights,
        meta,
        source,
        ref,
        os.environ["X67_REV"],
        RetryContext,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
