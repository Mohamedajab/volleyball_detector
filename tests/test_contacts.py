import numpy as np
import pandas as pd
from src.volleyball_metrics import estimate_contacts


def test_pose_gate_keeps_adjacent_frame_contact_and_skips_distant_player(monkeypatch):
    from unittest.mock import Mock
    from src import pose_enrichment as pose

    capture = Mock()
    capture.get.return_value = 10
    capture.read.return_value = (True, np.zeros((100, 100, 3), np.uint8))
    predict = Mock(return_value={"left_wrist_x": 20})
    monkeypatch.setattr(pose.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(pose, "estimate_pose_features", predict)
    players = pd.DataFrame(
        [
            dict(
                frame_number=10,
                bbox_x1=x,
                bbox_y1=0,
                bbox_x2=x + 20,
                bbox_y2=50,
                bbox_center_x=x + 10,
            )
            for x in [0, 70]
        ]
    )
    balls = pd.DataFrame(
        [
            dict(frame_number=n, ball_center_x=x, ball_center_y=y)
            for n, x, y in [(10, 50, 95), (11, 24, 40)]
        ]
    )
    result = pose.enrich_hands_near_ball("unused", players, balls, object())
    predict.assert_called_once()
    assert result.left_wrist_x.iloc[0] == 20
    assert np.isnan(result.left_wrist_x.iloc[1])


def test_contact_requires_hand_proximity_and_reports_calibrated_height():
    players = pd.DataFrame(
        [
            {
                "frame_number": frame,
                "timestamp_seconds": frame / 30,
                "track_id": 1,
                "raw_track_id": 8,
                "roster_id": "P1",
                "court_x_m": 4.0,
                "court_y_m": 5.0,
                "bbox_x1": 400,
                "bbox_y1": 300,
                "bbox_x2": 500,
                "bbox_y2": 650,
                "bbox_center_x": 450,
                "bbox_center_y": 475,
                "left_wrist_x": 450,
                "left_wrist_y": 400,
                "right_wrist_x": 460,
                "right_wrist_y": 400,
            }
            for frame in (9, 10, 11)
        ]
    )
    balls = pd.DataFrame(
        [
            {
                "frame_number": 9,
                "timestamp_seconds": 0.3,
                "ball_center_x": 430,
                "ball_center_y": 410,
                "court_x_m": 4,
                "court_y_m": 5,
                "confidence": 0.9,
            },
            {
                "frame_number": 10,
                "timestamp_seconds": 1 / 3,
                "ball_center_x": 450,
                "ball_center_y": 400,
                "court_x_m": 4,
                "court_y_m": 5,
                "confidence": 0.9,
            },
            {
                "frame_number": 11,
                "timestamp_seconds": 11 / 30,
                "ball_center_x": 446,
                "ball_center_y": 370,
                "court_x_m": 4,
                "court_y_m": 5,
                "confidence": 0.9,
            },
        ]
    )
    projection = np.array(
        [[100, 0, 0, 50], [0, 0, -100, 700], [0, 0, 0, 1]], dtype=float
    )
    events = estimate_contacts(players, balls, ["P1"], 30, projection)
    assert len(events) == 1
    assert events.iloc[0].action_guess == "set contact candidate"
    assert 2.8 < events.iloc[0].contact_height_estimate_m < 3.2
    assert events.iloc[0].event_confidence > 0.5


def test_ball_passing_far_from_hands_is_not_contact():
    players = pd.DataFrame(
        [
            {
                "frame_number": 2,
                "timestamp_seconds": 0.1,
                "track_id": 1,
                "raw_track_id": 1,
                "roster_id": "P1",
                "court_x_m": 4,
                "court_y_m": 5,
                "bbox_x1": 100,
                "bbox_y1": 100,
                "bbox_x2": 200,
                "bbox_y2": 400,
                "bbox_center_x": 150,
                "bbox_center_y": 250,
                "left_wrist_x": 160,
                "left_wrist_y": 160,
                "right_wrist_x": 140,
                "right_wrist_y": 160,
            }
        ]
    )
    balls = pd.DataFrame(
        [
            {
                "frame_number": f,
                "timestamp_seconds": f / 30,
                "ball_center_x": 600 + f * 5,
                "ball_center_y": 50,
                "court_x_m": 1,
                "court_y_m": 1,
                "confidence": 0.9,
            }
            for f in (1, 2, 3)
        ]
    )
    assert estimate_contacts(players, balls, ["P1"], 30).empty
