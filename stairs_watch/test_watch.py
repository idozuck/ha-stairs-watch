import sys
import numpy as np
from app import watch
from detector import PersonDetector
from pathlib import Path


class Fake:
    """Plays one scripted person height (or None) per 0.5 s."""
    def __init__(self, heights): self.h, self.t = heights, 0.0
    def next(self, after, timeout):
        if after >= len(self.h): self.t += timeout; return after, None
        self.t += 0.5
        return after + 1, (after, self.h[after])
    def detect(self, frame):
        return [(0.8, .4, 1 - frame[1], .6, 1.0)] if frame[1] else []


def run(heights):
    f = Fake(heights)
    return watch(f, f.detect, 10, 6, clock=lambda: f.t)


N = None
CASES = {
    "down normal": ([N, .42, .43, .50, .56, .7, .9], "down"),
    "down already mid stairs": ([.62, .70, .88, .97], "down"),
    "down seen only near": ([.95, .97] + [N] * 25, "down"),
    "down single near frame": ([.92] + [N] * 25, "down"),
    "up from mid stairs": ([.70, .60, .50, .43] + [N] * 25, "up"),
    "up from bottom": ([.97, .95, .8, .6, .45] + [N] * 25, "up"),
    "up, already at top": ([.43, .42] + [N] * 25, "unclear"),
    "up, already gone": ([N] * 30, "nobody"),
    "stands at top then comes down": ([.43] * 18 + [.45, .52, .6, .8], "down"),
    "one bad box while standing at top": ([.43, .43, .43, .60, .43, .43] + [N] * 25, "unclear"),
    "camera down": ([], "camera_error"),
}
bad = 0
for name, (heights, want) in CASES.items():
    got, _, info = run(heights)
    bad += got != want
    print("ok  " if got == want else "FAIL", name, got, info)
model = Path(__file__).with_name("nanodet.onnx")
if model.exists():
    assert PersonDetector(model, 0.45)(np.zeros((270, 480, 3), np.uint8)) == []
    print("ok   model loads")
sys.exit(bool(bad))
