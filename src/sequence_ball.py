"""Batched volleyball-trained temporal inference, with explicit frame alignment.

VballNet V4 contract and MIT attribution: models/vballnet_v4.provenance.json.
Predictions are measured neural outputs; missing frames are never invented.
"""

from pathlib import Path

import cv2
import numpy as np

from .detection import Detection


class SequenceBallDetector:
    def __init__(self, path: Path, threshold=0.5, session=None):
        if session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        self.session = session
        info = session.get_inputs()[0]
        if len(info.shape) != 4 or info.shape[1:] != [9, 288, 512]:
            raise ValueError("VballNet V4 expects grayscale input [1,9,288,512].")
        self.name = info.name
        self.threshold = max(0.5, float(threshold))

    def predict_batch(self, frames):
        if not 1 <= len(frames) <= 9:
            raise ValueError("Provide one to nine consecutive frames.")
        images = [
            cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (512, 288)).astype(
                np.float32
            )
            / 255.0
            for frame in frames
        ]
        # End padding preserves output index i -> actual frame i, unlike sliding
        # the last partial batch to the end of a full sequence.
        padded = images + [images[-1]] * (9 - len(images))
        output = np.asarray(
            self.session.run(None, {self.name: np.stack(padded)[None]})[0]
        )
        if output.shape != (1, 18, 288, 512) or not np.isfinite(output).all():
            raise ValueError("VballNet V4 returned invalid heatmap/radius planes.")
        predictions = []
        for i, frame in enumerate(frames):
            heatmap = output[0, i]
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                (heatmap >= self.threshold).astype(np.uint8)
            )
            candidates = []
            sx, sy = frame.shape[1] / 512, frame.shape[0] / 288
            for component in range(1, count):
                x, y, width, height, area = stats[component]
                if area < 2 or width > 50 or height > 50:
                    continue
                local = heatmap[y : y + height, x : x + width]
                weights = local * (labels[y : y + height, x : x + width] == component)
                yy, xx = np.indices(weights.shape)
                cx = x + float((weights * xx).sum() / weights.sum())
                cy = y + float((weights * yy).sum() / weights.sum())
                radius = float(output[0, 9 + i, round(cy), round(cx)]) * frame.shape[1]
                radius = float(np.clip(radius, 2, frame.shape[1] * 0.025))
                candidates.append(
                    Detection(
                        (
                            cx * sx - radius,
                            cy * sy - radius,
                            cx * sx + radius,
                            cy * sy + radius,
                        ),
                        float(weights.max()),
                        0,
                        "volleyball",
                    )
                )
            predictions.append(sorted(candidates, key=lambda d: -d.confidence))
        return predictions

    def iter_video(self, video, start, end, progress=None):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError("Could not open video for temporal ball inference.")
        # Anchor batches to the source timeline: choosing another roster frame
        # must not arbitrarily change the temporal model's clip phase.
        number = start // 9 * 9
        cap.set(cv2.CAP_PROP_POS_FRAMES, number)
        try:
            while number < end:
                frames = []
                for _ in range(min(9, end - number)):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames.append(frame)
                if not frames:
                    break
                for offset, candidates in enumerate(self.predict_batch(frames)):
                    if number + offset >= start:
                        yield number + offset, candidates, frames[offset].shape
                number += len(frames)
                if progress:
                    progress(
                        (number - start) / max(1, end - start),
                        f"Temporal ball model: frame {number} / {end}",
                    )
        finally:
            cap.release()
