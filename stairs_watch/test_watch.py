"""Deterministic tests for the exact post-trigger motion window."""
import unittest
import numpy as np
from app import Motion, watch, WINDOW


def scene(x=None, level=40):
    img = np.full((270, 480, 3), level, np.uint8)
    if x is not None:
        img[60:180, x:x+65] = 180
    return img


class FakeFrames:
    def __init__(self, steps, start=0.0):
        self.steps, self.t = steps, start

    def next(self, after, timeout):
        if after >= len(self.steps) or self.steps[after][0] > self.t + timeout:
            self.t += timeout
            return after, None, None
        captured, frame = self.steps[after]
        self.t = max(self.t, captured)
        return after + 1, frame, captured


class WatchTests(unittest.TestCase):
    def run_watch(self, steps, start=0.0, trigger=0.0):
        f = FakeFrames(steps, start)
        return watch(f, trigger, clock=lambda: f.t)

    def test_motion_immediate(self):
        verdict, frame, stats = self.run_watch([(0.2, scene()), (0.6, scene(120))])
        self.assertEqual(verdict, "down")
        self.assertIsNotNone(frame)
        self.assertLess(stats["total_s"], WINDOW)

    def test_up_or_down_same_result(self):
        self.assertEqual(self.run_watch([(0.1, scene(150)), (0.4, scene(70))])[0], "down")

    def test_still_scene(self):
        self.assertEqual(self.run_watch([(i/2, scene(100)) for i in range(1, 11)])[0], "nobody")

    def test_global_light_is_not_motion(self):
        steps = [(0.1, scene()), (0.3, scene(level=170)), (1.0, scene(level=170))]
        self.assertEqual(self.run_watch(steps)[0], "nobody")

    def test_camera_unavailable(self):
        self.assertEqual(self.run_watch([])[0], "camera_error")

    def test_one_frame_is_not_enough(self):
        self.assertEqual(self.run_watch([(4.8, scene())])[0], "camera_error")

    def test_motion_after_deadline_is_ignored(self):
        steps = [(0.1, scene()), (4.9, scene()), (5.1, scene(100))]
        verdict, _, info = self.run_watch(steps)
        self.assertEqual(verdict, "nobody")
        self.assertLessEqual(info["total_s"], 5)

    def test_late_worker_does_not_extend_window(self):
        steps = [(4.4, scene()), (4.9, scene()), (5.2, scene(100))]
        self.assertEqual(self.run_watch(steps, start=4.0)[0], "nobody")

    def test_pretrigger_frame_not_used_as_baseline(self):
        steps = [(-0.1, scene()), (0.1, scene(100)), (0.5, scene(100))]
        self.assertEqual(self.run_watch(steps)[0], "nobody")

    def test_camera_noise(self):
        rng = np.random.default_rng(8)
        base = scene(100).astype(np.int16)
        steps = [(i/5, np.clip(base+rng.integers(-4,5,base.shape),0,255).astype(np.uint8))
                 for i in range(1, 6)]
        self.assertEqual(self.run_watch(steps)[0], "nobody")


if __name__ == "__main__":
    unittest.main()
