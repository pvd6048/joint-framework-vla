import tempfile
import unittest
from pathlib import Path

from joint.metadata import fingerprints


class Metadata(unittest.TestCase):
    def test_optional_relative_stats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            meta = root / "meta"
            meta.mkdir()
            (root / "READY").write_text("[]")
            for name in ("stats.json", "episodes.jsonl", "modality.json"):
                (meta / name).write_text("{}")
            self.assertNotIn("relative_stats.json", fingerprints(root, False))
            with self.assertRaises(FileNotFoundError):
                fingerprints(root, True)
            (meta / "relative_stats.json").write_text("{}")
            self.assertIn("relative_stats.json", fingerprints(root, False))
            self.assertEqual(fingerprints(root, False), fingerprints(root, True))
            (meta / "stats.json").unlink()
            with self.assertRaises(FileNotFoundError):
                fingerprints(root, False)
