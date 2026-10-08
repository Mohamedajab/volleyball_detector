import numpy as np
import pandas as pd
from src.precision import (
    evaluate_ball_labels,
    smooth_team_positions,
    filter_ball_outliers,
)
from src.calibration import validate_corner_points
from src.camera_3d import estimate_height_above_ground, project_point
from src.roster import team_records
from src.stat_sheet import build_stat_sheet


def test_ball_benchmark_counts_mislocalisation_as_fp_and_fn():
    labels = [
        dict(frame_number=1, visible=True, x=10, y=10),
        dict(frame_number=2, visible=True, x=30, y=30),
        dict(frame_number=3, visible=False),
    ]
    predictions = [
        dict(frame_number=1, ball_center_x=11, ball_center_y=10),
        dict(frame_number=2, ball_center_x=200, ball_center_y=30),
        dict(frame_number=3, ball_center_x=10, ball_center_y=10),
    ]
    result = evaluate_ball_labels(labels, predictions)
    assert (
        result["true_positives"],
        result["false_positives"],
        result["false_negatives"],
    ) == (1, 2, 1)
    assert result["precision"] == 1 / 3
    assert result["recall"] == 0.5


def test_no_labels_is_not_perfect_accuracy():
    assert evaluate_ball_labels([], [])["precision"] is None


def test_crossed_and_concave_courts_are_rejected():
    assert not validate_corner_points([(20, 20), (200, 200), (200, 20), (20, 200)])[0]
    assert not validate_corner_points([(20, 20), (200, 20), (30, 30), (20, 200)])[0]


def test_nonlinear_height_recovery_and_negative_height_rejection():
    p = np.array([[100, 5, 10, 500], [0, 50, -100, 600], [0, 0.02, 0.16, 1.0]])
    pixel = project_point(p, (4, 5, 4.1))
    height, error = estimate_height_above_ground(p, (4, 5), pixel)
    assert abs(height - 4.1) < 1e-8 and error < 1e-8
    assert (
        estimate_height_above_ground(p, (4, 5), project_point(p, (4, 5, -0.1)))[0]
        is None
    )


def test_roster_seeding_does_not_assign_before_selected_frame():
    rows = [
        dict(
            frame_number=f,
            timestamp_seconds=f / 30,
            track_id=7,
            court_x_m=3,
            court_y_m=4,
            detection_confidence=0.9,
        )
        for f in range(10)
    ]
    result = team_records(pd.DataFrame(rows), [7], seed_frame=5)
    assert result.frame_number.min() == 5


def test_smoothing_does_not_bridge_identity_gaps():
    data = pd.DataFrame(
        dict(
            track_id=[1] * 6,
            frame_number=[0, 1, 2, 60, 61, 62],
            timestamp_seconds=[0, 0.03, 0.06, 2, 2.03, 2.06],
            court_x_m=[1, 1, 9, 5, 5, 5],
            court_y_m=[2] * 6,
        )
    )
    result = smooth_team_positions(data)
    assert result.court_x_m.iloc[0] == 1
    assert result.court_x_m.iloc[3] == 5
    assert result.court_x_m_raw.iloc[2] == 9


def test_unreviewed_kill_never_counts_in_official_sheet():
    events = [
        dict(Player="P1", Event="Kill", Reviewed=False),
        dict(Player="P1", Event="Kill", Reviewed=True),
        dict(Player="P1", Event="Attack error", Reviewed=True),
    ]
    row = build_stat_sheet(events, ["P1"]).iloc[0]
    assert (
        row["Kills"] == 1
        and row["Attack attempts"] == 2
        and row["Hitting percentage"] == 0
    )
    assert build_stat_sheet([], ["P1"]).iloc[0]["Kills"] == 0


def test_ball_teleport_rejected_but_real_contact_turn_preserved():
    rows = pd.DataFrame(
        dict(
            frame_number=range(5),
            ball_center_x=[0, 10, 900, 20, 10],
            ball_center_y=[100] * 5,
        )
    )
    assert filter_ball_outliers(rows, 1920).frame_number.tolist() == [0, 1, 3, 4]
