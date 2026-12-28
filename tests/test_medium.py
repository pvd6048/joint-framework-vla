import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from joint.auxiliary import divide, practice_ids
from joint.bottom import GROUP
from joint.conventional import draw, pools
from joint.medium import backed, resume_state, selected
from joint.run import save
from vlu.config import RECIPE


class MockLoader:
    def __init__(self):
        self.episodes_metadata = [{"length": 30 + i} for i in range(20)]
        self.reads = []

    def __getitem__(self, i):
        self.reads.append(i)
        return range(self.episodes_metadata[i]["length"])


class Medium(unittest.TestCase):
    def test_training_equivalence(self):
        pos = list(range(1, 20, 2))
        loader = MockLoader()
        prior = SimpleNamespace(
            index=[(e, j) for e, p in enumerate(pos) for j in range(30 + p - 16 + 1)]
        )
        train, practice, test = divide(prior.index)
        new = selected(loader, pos, 16, train)
        self.assertEqual(loader.reads, pos[: len(train)])
        self.assertEqual(practice_ids(new.index, [train, practice, test]), practice)
        self.assertEqual(new.index, prior.index)
        split = {**dict.fromkeys(GROUP, train), "test": dict.fromkeys(GROUP, test)}
        old_pool, new_pool = [
            pools(dict.fromkeys(GROUP, d), split, GROUP) for d in (prior, new)
        ]
        self.assertEqual(old_pool, new_pool)
        for step in range(RECIPE.learn_steps):
            self.assertEqual(
                draw(new_pool, step, RECIPE.batch_size, GROUP),
                draw(old_pool, step, RECIPE.batch_size, GROUP),
            )
        self.assertEqual(list(selected(loader, pos, 16, [1, 4]).episodes), [1, 4])

    def test_mapped_arrays_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.arange(8 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
            frames = list(backed(a, d))
            np.testing.assert_array_equal(np.stack(frames), a)
            self.assertEqual(list(Path(d).iterdir()), [])
            path = Path(d) / "resume.pt"
            p = torch.nn.Parameter(torch.ones(3))
            opt = torch.optim.AdamW([p])
            p.sum().backward()
            opt.step()
            save(
                {"weights": p.detach(), "optimizer": opt.state_dict(), "step": 500},
                path,
            )
            state = resume_state(path)
            opt.load_state_dict(state["optimizer"])
            torch.testing.assert_close(p, state["weights"], rtol=0, atol=0)
            self.assertEqual(state["step"], 500)
