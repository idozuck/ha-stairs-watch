import sys
import numpy as np
from app import Motion, watch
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


class Moving:
    def update(self, frame): pass
    def moved(self, box): return 1.0


def run(heights):
    f = Fake(heights)
    return watch(f, f.detect, 10, 6, clock=lambda: f.t, motion=Moving())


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
    "down, already close to the camera": ([.95, .97, .96] + [N] * 25, "down"),
    "up, starting close to the camera": ([.97, .95, .8, .6, .45] + [N] * 25, "up"),
}
bad = 0
for name, (heights, want) in CASES.items():
    got, _, info = run(heights)
    bad += got != want
    print("ok  " if got == want else "FAIL", name, got, info)


class Scene(Fake):
    """Real pixels: a still 'mat' the detector always reports, plus an optional walker."""
    def next(self, after, timeout):
        n, f = super().next(after, timeout)
        if f is None: return n, None
        img = np.full((270, 480, 3), 40, np.uint8)
        img = np.clip(img + np.random.default_rng(n).integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
        img[30:, :175] = 90
        if f[1]:
            top = int(270 * (1 - f[1])); x = 230 + (n % 2) * 8
            body = img[top:, x:x + int(80 * f[1]) + 20]
            stripes = (np.arange(body.shape[0]) // 12 + n) % 2 * 120 + 80  # Limbs and clothes move.
            body[:] = stripes[:, None, None]
        self.now = f[1]
        return n, img
    def detect(self, frame):
        mat = [(0.49, 0.0, .03, .37, .99)]
        return mat + ([(0.45, .46, 1 - self.now, .5 + .2 * self.now, 1.0)] if self.now else [])


for name, heights, want in (("still furniture only", [N] * 30, "nobody"),
                            ("furniture and someone coming down", [N, .42, .45, .52, .6, .75, .9], "down"),
                            ("furniture and someone going up", [.9, .8, .65, .5, .42] + [N] * 25, "up")):
    f = Scene(heights)
    got, _, info = watch(f, f.detect, 10, 6, clock=lambda: f.t, motion=Motion())
    bad += got != want
    print("ok  " if got == want else "FAIL", name, got, info)
# Someone already close is reported after three looks, not when the window ends.
got, _, info = run([.95, .97, .96] + [N] * 25)
fast = got == "down" and info["total_s"] <= 1.5
bad += not fast
print("ok  " if fast else "FAIL", "close person decided quickly", info)
model = Path(__file__).with_name("nanodet.onnx")
if model.exists():
    assert PersonDetector(model, 0.45)(np.zeros((270, 480, 3), np.uint8)) == []
    detector = PersonDetector(model, 0.45)
    assert detector.net is not detector.square, "Wide detector did not load"
    assert detector(np.zeros((480, 270, 3), np.uint8)) == []
    assert detector(np.zeros((270, 480, 3), np.uint8)) == []
    print("ok   wide and square models load")
    f = Scene([None] * 30)
    verdict, _, info = watch(f, detector, 3, 0, clock=lambda: f.t)
    assert verdict == "nobody" and info["checks"] == 0 and info["skipped"] == 7
    print("ok   still scene avoids inference and respects deadline")
sys.exit(bool(bad))
