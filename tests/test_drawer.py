import tempfile
from pathlib import Path
import unittest
import importlib.util
import numpy as np
from joint.drawer_sim import KEYS, Recorder
from joint.drawer import movie


class Drawer(unittest.TestCase):
    def test_record(self):
        obs = {"state." + k: [0.25] for k in KEYS}
        obs.update(
            {
                "video.image": np.zeros((4, 4, 3), dtype=np.uint8),
                "video.wrist_image": np.ones((4, 4, 3), dtype=np.uint8),
            }
        )

        class Fake:
            _env = None

            def _process_observation(self, raw):
                return obs

            def step(self, actions):
                return (obs, 0, False, False, {"success": False})

        rec = Recorder(Fake())
        rec._process_observation({})
        rec.step({"action." + k: np.array([0.75]) for k in KEYS})
        self.assertEqual(len(rec.frames), 2)
        self.assertEqual(rec.rows[1]["command"]["gripper"], 0.75)
        self.assertIsNone(rec.rows[0]["command"])
        self.assertTrue(rec.frames[0][1].all())

    @unittest.skipUnless(
        importlib.util.find_spec("av") and importlib.util.find_spec("PIL"),
        "video dependencies",
    )
    def test_video(self):
        import av

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "clip.mp4"
            clips = [
                (str(i), np.full((2 + i, 2, 64, 64, 3), i * 90, dtype=np.uint8))
                for i in range(3)
            ]
            movie(file, clips)
            with av.open(str(file)) as src:
                frames = list(src.decode(video=0))
                self.assertEqual(len(frames), 4)
                self.assertEqual(frames[-1].width, 1056)
                self.assertGreater(
                    frames[-1].to_ndarray(format="rgb24")[200, 800].mean(), 150
                )
