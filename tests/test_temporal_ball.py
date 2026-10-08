from types import SimpleNamespace
import numpy as np
from src.temporal_ball import TemporalBallDetector


class Session:
    def get_inputs(self):
        return [SimpleNamespace(name="rgb", shape=[1, 9, 32, 64])]

    def run(self, outputs, inputs):
        assert inputs["rgb"].shape == (1, 9, 32, 64)
        assert inputs["rgb"].dtype == np.float32
        result = np.zeros((1, 3, 32, 64), dtype=np.float32)
        result[0, 2, 10:13, 20:23] = 0.9
        return [result]


def test_temporal_buffer_does_not_duplicate_early_frames():
    detector = TemporalBallDetector(None, session=Session())
    frame = np.zeros((320, 640, 3), dtype=np.uint8)
    assert detector.detect(frame) == [] and detector.detect(frame) == []
    detections = detector.detect(frame)
    assert len(detections) == 1
    assert detections[0].bbox == (200, 100, 230, 130)
