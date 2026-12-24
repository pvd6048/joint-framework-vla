import unittest

from joint.bottom import GROUP, extend
from joint.bottom_data import IDS, TEXT, paths, select
from joint.conventional import draw
from vlu.tasks import GOAL_TASK_NAMES


class BottomTest(unittest.TestCase):
    def test_subset(self):
        tasks = [{"task_index": 72, "task": TEXT}]
        rows = [{"episode_index": i, "length": 125, "tasks": [TEXT]} for i in IDS]
        self.assertEqual(select(rows, tasks), rows)
        self.assertEqual(len(set(paths())), 3 * 46)
        for i in (0, 3):
            with self.assertRaises(ValueError):
                select(
                    [
                        *rows[:-1],
                        dict(rows[-1], tasks=[GOAL_TASK_NAMES[i].replace("_", " ")]),
                    ],
                    tasks,
                )

    def test_balanced(self):
        def plan():
            return {
                "tasks": "FGHIJ",
                "aux_splits": dict.fromkeys("FGHIJ"),
                "selection": {**dict.fromkeys("FGHIJ"), "test": dict.fromkeys("FGHIJ")},
            }

        result = extend(plan())
        self.assertEqual([len(s) for s in result["aux_splits"]["K"]], [23, 21, 2])
        self.assertEqual(set(result["selection"]), set("FGHIJK") | {"test"})
        pool = {k: [(0, 0)] for k in GROUP}
        keys = [k for i in range(6) for k, _ in draw(pool, i, 16, GROUP)]
        self.assertEqual(set(keys), set("FGHIJK"))
        self.assertTrue(all(keys.count(k) == 16 for k in GROUP))
        for k in "AD":
            bad = plan()
            bad["selection"][k] = [0]
            with self.assertRaises(ValueError):
                extend(bad)
