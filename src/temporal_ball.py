"""Optional VballNet-compatible ONNX inference; no third-party weights bundled.

Model contract: RGB triplet, NCHW [1,9,H,W], heatmaps [1,3,H,W].
Source contract: https://github.com/asigatchov/vball-net (MIT).
"""

from collections import deque
from pathlib import Path
import cv2
import numpy as np
from .detection import Detection


class TemporalBallDetector:
    def __init__(self, path: Path, threshold=0.5, session=None):
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "Temporal ball weights found but ONNX Runtime is missing. Install requirements-ml.txt."
                ) from exc
            session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
        self.session = session
        info = session.get_inputs()[0]
        if (
            len(info.shape) != 4
            or info.shape[1] != 9
            or not all(isinstance(n, int) and n > 0 for n in info.shape[2:])
        ):
            raise ValueError("Temporal model must have fixed input [1,9,H,W].")
        self.name, self.height, self.width = info.name, info.shape[2], info.shape[3]
        self.frames = deque(maxlen=3)
        self.threshold = max(0.5, threshold)

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.width, self.height)).astype(np.float32) / 255.0
        self.frames.append(resized)
        if len(self.frames) < 3:
            return []
        tensor = np.concatenate(list(self.frames), axis=2).transpose(2, 0, 1)[None]
        output = np.asarray(self.session.run(None, {self.name: tensor})[0])
        if (
            output.shape != (1, 3, self.height, self.width)
            or not np.isfinite(output).all()
        ):
            raise ValueError(
                "Temporal model must return finite [1,3,H,W] probability heatmaps."
            )
        heatmap = output[0, 2]
        contours, _ = cv2.findContours(
            (heatmap >= self.threshold).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        candidates = []
        sx, sy = frame.shape[1] / self.width, frame.shape[0] / self.height
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > self.width * 0.12 or h > self.height * 0.12:
                continue
            score = float(heatmap[y : y + h, x : x + w].max())
            candidates.append(
                Detection(
                    (x * sx, y * sy, (x + w) * sx, (y + h) * sy), score, 0, "volleyball"
                )
            )
        return sorted(candidates, key=lambda d: -d.confidence)
