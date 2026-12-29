"""NanoDet person detector (OpenCV Zoo, COCO class 0) on cv2.dnn."""
import hashlib
import struct
from pathlib import Path

import cv2
import numpy as np

SIZE = 416
STRIDES = (8, 16, 32, 64)
REG_MAX = 7
MEAN = np.array([103.53, 116.28, 123.675], np.float32)
STD = np.array([57.375, 57.12, 58.395], np.float32)


def wide_model(path):
    """Specialize the pinned OpenCV Zoo export for 416x288 at startup.

    Drop 64 rows of letterbox on each side, aligned to every feature stride.
    These fixed-width substitutions cover the shuffle/resize shape constants
    and tensor shape metadata only. Reject any other graph or output digest.
    """
    model = Path(path).read_bytes()
    if hashlib.sha256(model).hexdigest() != "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186":
        raise ValueError("Unknown NanoDet export")

    def dim(i):
        # Two-byte protobuf varint, including the padded encoding of 117.
        return bytes([10, 3, 8, 128 + i % 128, i // 128])

    model = model.replace(dim(416) * 2, dim(288) + dim(416))
    for width in (52, 26, 13):
        height = width * 9 // 13
        model = model.replace(struct.pack("<qq", width, width), struct.pack("<qq", height, width))
        model = model.replace(dim(width * width), dim(height * width))
        model = model.replace(bytes([10, 2, 8, width]) * 2, bytes([10, 2, 8, height, 10, 2, 8, width]))
    if hashlib.sha256(model).hexdigest() != "f9ef5b670a0f94d5f25ed77e3df9a92b514ce25b1b93fee1b231b7f856176877":
        raise ValueError("Unexpected shape conversion")
    return cv2.dnn.readNetFromONNX(np.frombuffer(model, np.uint8))


class PersonDetector:
    def __init__(self, path, threshold=0.4):
        self.path = path
        self.square = None
        self.lut = ((np.arange(256, dtype=np.float32)[:, None] - MEAN) / STD).reshape(256, 1, 3)
        try:
            self.net = wide_model(path)
            self.net.setInput(np.zeros((1, 3, 288, SIZE), np.float32))
            shapes = {o.shape[1:] for o in self.net.forward(self.net.getUnconnectedOutLayersNames())}
            if shapes != {(n, c) for n in (1872, 468, 117) for c in (80, 32)}:
                raise ValueError("Unexpected output grid")
        except (cv2.error, ValueError):
            self.net = self.square = cv2.dnn.readNet(str(path))
            print("Using original square detector", flush=True)
        self.threshold = threshold
        self.project = np.arange(REG_MAX + 1, dtype=np.float32)

    def __call__(self, frame):
        """Return [(score, x1, y1, x2, y2)] in fractions of the frame, best first."""
        h, w = frame.shape[:2]
        scale = SIZE / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        height = 288 if nh <= 288 and self.net is not self.square else SIZE
        if height == SIZE and self.square is None:
            self.square = cv2.dnn.readNet(str(self.path))
        net = self.net if height == 288 else self.square
        top, left = (height - nh) // 2, (SIZE - nw) // 2
        canvas = np.zeros((height, SIZE, 3), np.uint8)
        cv2.resize(frame, (nw, nh), dst=canvas[top:top + nh, left:left + nw])
        net.setInput(cv2.dnn.blobFromImage(cv2.LUT(canvas, self.lut)))
        outs = [np.squeeze(o) for o in net.forward(net.getUnconnectedOutLayersNames())]
        cls = {o.shape[0]: o for o in outs if o.shape[1] == 80}
        reg = {o.shape[0]: o for o in outs if o.shape[1] == 4 * (REG_MAX + 1)}
        boxes, scores = [], []
        for stride in STRIDES:
            n = int(np.ceil(SIZE / stride))
            cells = n * ((height + stride - 1) // stride)
            if cells not in cls:
                continue
            person = cls[cells][:, 0]
            keep = np.flatnonzero(person >= self.threshold)
            if not len(keep):
                continue
            cx = (keep % n) * stride + 0.5 * (stride - 1)
            cy = (keep // n) * stride + 0.5 * (stride - 1)
            d = reg[cells][keep].reshape(-1, REG_MAX + 1)
            d = np.exp(d - d.max(1, keepdims=True))
            d = ((d / d.sum(1, keepdims=True)) @ self.project).reshape(-1, 4) * stride
            for x, y, (l, t, r, b), s in zip(cx, cy, d, person[keep]):
                x1, y1 = max(0, (x - l - left) / nw), max(0, (y - t - top) / nh)
                x2, y2 = min(1, (x + r - left) / nw), min(1, (y + b - top) / nh)
                boxes.append([x1 * 1000, y1 * 1000, (x2 - x1) * 1000, (y2 - y1) * 1000])
                scores.append(float(s))
        if not boxes:
            return []
        idx = np.array(cv2.dnn.NMSBoxes(boxes, scores, self.threshold, 0.5)).ravel()
        out = [(scores[i], boxes[i][0] / 1000, boxes[i][1] / 1000,
                (boxes[i][0] + boxes[i][2]) / 1000, (boxes[i][1] + boxes[i][3]) / 1000) for i in idx]
        return sorted(out, reverse=True)
