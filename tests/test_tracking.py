from src.detection import Detection
from src.tracking import CentroidTracker
from src.tracking import run_tracking_on_video
import cv2
import numpy as np
from pathlib import Path
import yaml


def test_centroid_tracker_keeps_id_for_nearby_detection():
    tracker = CentroidTracker(max_distance_px=50, max_missing_frames=2)

    first = tracker.update(
        [Detection((0, 0, 20, 40), 0.9, 0, "person")],
        frame_number=0,
        timestamp_seconds=0.0,
    )
    second = tracker.update(
        [Detection((4, 0, 24, 40), 0.9, 0, "person")],
        frame_number=1,
        timestamp_seconds=0.033,
    )

    assert first[0].track_id == second[0].track_id


def test_tracking_persists_from_first_frame_and_keeps_weak_candidates(monkeypatch):
    class Capture:
        remaining = 3

        def isOpened(self):
            return True

        def get(self, key):
            return 30 if key == cv2.CAP_PROP_FPS else 3

        def set(self, *_):
            pass

        def read(self):
            self.remaining -= 1
            return (
                (True, np.zeros((80, 120, 3), np.uint8))
                if self.remaining >= 0
                else (False, None)
            )

        def release(self):
            pass

    class Model:
        callbacks = {}
        calls = []

        def track(self, frame, **kwargs):
            config = yaml.safe_load(Path(kwargs["tracker"]).read_text())
            assert config["track_high_thresh"] == 0.6
            assert config["new_track_thresh"] == 0.6
            assert config["track_low_thresh"] == 0.1
            self.calls.append(kwargs)
            return [None]

    monkeypatch.setattr("src.tracking.cv2.VideoCapture", lambda _: Capture())
    monkeypatch.setattr("src.tracking._observations_from_tracked_result", lambda *_: [])
    model = Model()
    run_tracking_on_video("unused", model, np.eye(3), 0.6, 90, 30)
    assert len(model.calls) == 3
    assert all(call["persist"] and call["conf"] == 0.1 for call in model.calls)
