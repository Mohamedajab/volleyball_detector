from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from src.sequence_ball import SequenceBallDetector


class FakeSession:
    def get_inputs(self):
        return [SimpleNamespace(name="clip", shape=["B", 9, 288, 512])]

    def run(self, _, inputs):
        self.tensor = inputs["clip"]
        output = np.zeros((1, 18, 288, 512), dtype=np.float32)
        for i in range(9):
            output[0, i, 100:103, 20 + i : 23 + i] = 0.9
            output[0, i + 9] = 0.01
        return [output]


def test_partial_batch_frame_alignment_and_radius():
    session = FakeSession()
    model = SequenceBallDetector(Path("unused"), session=session)
    frames = [np.full((576, 1024, 3), i * 20, np.uint8) for i in range(3)]
    result = model.predict_batch(frames)
    assert len(result) == 3
    assert session.tensor.shape == (1, 9, 288, 512)
    assert np.allclose(session.tensor[0, 3], session.tensor[0, 2])
    assert [(d[0].bbox[0] + d[0].bbox[2]) / 2 for d in result] == pytest.approx(
        [42, 44, 46]
    )
    assert result[0][0].bbox[2] - result[0][0].bbox[0] == pytest.approx(20.48)


def test_actual_bundled_model_contract():
    from src.config import MODELS_DIR

    model = SequenceBallDetector(MODELS_DIR / "vballnet_v4.onnx")
    assert len(model.predict_batch([np.zeros((360, 640, 3), np.uint8)])) == 1
