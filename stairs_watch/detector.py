"""NanoDet person detector (OpenCV Zoo, COCO class 0) on cv2.dnn."""
import cv2
import numpy as np

SIZE = 416
STRIDES = (8, 16, 32, 64)
REG_MAX = 7
MEAN = np.array([103.53, 116.28, 123.675], np.float32)
STD = np.array([57.375, 57.12, 58.395], np.float32)


class PersonDetector:
    def __init__(self, path, threshold=0.4):
        self.net = cv2.dnn.readNet(str(path))
        self.names = self.net.getUnconnectedOutLayersNames()
        self.threshold = threshold
        self.project = np.arange(REG_MAX + 1, dtype=np.float32)

    def __call__(self, frame):
        """Return [(score, x1, y1, x2, y2)] in fractions of the frame, best first."""
        h, w = frame.shape[:2]
        scale = SIZE / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
        canvas = np.zeros((SIZE, SIZE, 3), np.float32)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        canvas = (canvas - MEAN) / STD
        self.net.setInput(canvas.transpose(2, 0, 1)[None].astype(np.float32))
        outs = [np.squeeze(o) for o in self.net.forward(self.names)]
        cls = {o.shape[0]: o for o in outs if o.shape[1] == 80}
        reg = {o.shape[0]: o for o in outs if o.shape[1] == 4 * (REG_MAX + 1)}
        boxes, scores = [], []
        for stride in STRIDES:
            n = int(np.ceil(SIZE / stride))
            if n * n not in cls:
                continue
            person = cls[n * n][:, 0]
            keep = np.flatnonzero(person >= self.threshold)
            if not len(keep):
                continue
            cx = (keep % n) * stride + 0.5 * (stride - 1)
            cy = (keep // n) * stride + 0.5 * (stride - 1)
            d = reg[n * n][keep].reshape(-1, REG_MAX + 1)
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
