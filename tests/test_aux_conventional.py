import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from joint import aux_conventional as a
from joint.evaluate import simulate
from joint.mathops import AUX


class AuxConventional(TestCase):
    def setUp(self):
        sel = {k: list(range(20)) for k in "ABCDE"}
        sel.update(test={k: list(range(20, 24)) for k in "ABCDE"}, practice_frames=256)
        self.source = dict(
            revision=a.ridge.SOURCE,
            signature={},
            steps=10000,
            selection=sel,
            lr=0.0001,
            batch=16,
            micro=4,
            wd=0.00001,
            warmup=0.05,
            clip=1.0,
        )
        self.splits = {k: [[0, 1, 2, 3], [4, 5], [6, 7]] for k in AUX}

    def test_balanced_training_and_disjoint_sets(self):
        plan = a.make_plan(self.source, self.splits, "test", {})
        self.assertEqual(set(plan["selection"]), set(AUX) | {"test"})
        demos = {k: SimpleNamespace(index=[(j, 0) for j in range(8)]) for k in AUX}
        pool = a.ft.pools(demos, plan["selection"], AUX)
        draws = [r for i in range(5) for r in a.ft.draw(pool, i, 16, AUX)]
        for k in AUX:
            self.assertEqual(sum(t == k for t, _ in draws), 16)
        self.assertTrue(all(i < 4 for _, (i, _) in draws))
        self.splits["F"][1][0] = 0
        with self.assertRaises(ValueError):
            a.make_plan(self.source, self.splits, "test", {})
        self.splits["A"] = self.splits.pop("F")
        with self.assertRaises(ValueError):
            a.make_plan(self.source, self.splits, "test", {})

    def test_positive_rollouts(self):
        with patch("joint.evaluate.subprocess.run") as run:
            simulate(["sim"], {"JOINT_AUX_TASKS": AUX}, True)
            self.assertEqual(
                [call.args[0][-1] for call in run.call_args_list], list(AUX)
            )
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "rollouts").mkdir()
            for k in AUX:
                for j in range(3):
                    a.write(
                        root / "rollouts" / f"aux-{k}-{j:02}.json",
                        dict(
                            task=k,
                            init_index=j,
                            noise=ord(k) * 100 + j,
                            checkpoint="aux",
                            steps=50,
                            success=j == 1,
                        ),
                    )
            a.ridge.summarize(root, 3, False, AUX, "aux")
            self.assertEqual(a.ridge.read(root / "results.json")["successes"], 5)

    def test_only_aux_checkpoint_used(self):
        with tempfile.TemporaryDirectory() as name:
            runs = Path(name)
            root = runs / "new"
            root.mkdir()
            for path, data in [
                ("compare-07e1fe6531/ft/plan.json", self.source),
                ("aux-3b074e99b2/train/lora/splits.json", self.splits),
            ]:
                (runs / path).parent.mkdir(parents=True)
                a.write(runs / path, data)
            w = root / "weights.safetensors"

            def train(dest, plan, tasks):
                self.assertEqual(tasks, AUX)
                self.assertEqual(dest, root)
                w.write_bytes(b"F-J")

            with (
                patch.dict("os.environ", AFT_REV="test", JOINT_ADAPTER=""),
                patch.dict("vlu.tasks.TASKS"),
                patch.object(a, "signature", return_value={}),
                patch.object(a.ft, "train", side_effect=train),
                patch.object(a.ridge, "evaluate") as evaluate,
            ):
                a.main(root, "train")
                a.main(root, "eval-FT0")
                evaluate.assert_called_once_with(root / "FT0", w, {}, "FT0")
                w.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    a.main(root, "transfer")
