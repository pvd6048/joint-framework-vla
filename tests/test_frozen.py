import json
from pathlib import Path
import tempfile
import unittest
from joint.frozen import compare
from joint.mathops import STREAM


class Frozen(unittest.TestCase):
    def test_partial_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "E5"
            out = source.parent / "frozen"
            for root in (source, out):
                (root / "rollouts").mkdir(parents=True)
            for i, (_, seen) in enumerate(STREAM):
                for task in seen:
                    name = f"{i}-{task}-00.json"
                    record = dict(
                        checkpoint=i,
                        task=task,
                        init_index=0,
                        noise=100 * ord(task),
                        steps=300,
                        success=False,
                    )
                    (out / "rollouts" / name).write_text(json.dumps(record))
                    if i == 0:
                        (source / "rollouts" / name).write_text(
                            json.dumps(dict(record, success=True))
                        )
            rows = compare(source, out, 0)
            self.assertEqual(len(rows), 20)
            self.assertEqual(sum("E5" in row for row in rows), 3)
            self.assertTrue(rows[0]["E5"]["success"])
            self.assertFalse(rows[0]["frozen"]["success"])
            with self.assertRaisesRegex(ValueError, "unmatched"):
                compare(source, out, 1)
