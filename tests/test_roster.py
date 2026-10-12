import pandas as pd
import pytest
from src.roster import team_records


def row(frame, raw, x, y=4):
    return dict(
        frame_number=frame,
        timestamp_seconds=frame / 30,
        track_id=raw,
        court_x_m=x,
        court_y_m=y,
        detection_confidence=0.9,
    )


def test_crossing_people_keep_identity():
    rows = []
    for frame in range(60):
        rows += [row(frame, 11, 2 + frame * 0.08), row(frame, 22, 7 - frame * 0.08)]
    team = team_records(pd.DataFrame(rows), [11, 22])
    assert team.groupby("raw_track_id").track_id.nunique().max() == 1
    assert team[team.raw_track_id == 11].track_id.unique().tolist() == [1]


def test_far_side_and_extra_people_never_expand_roster():
    rows = [row(f, p, p) for f in range(4) for p in range(1, 9)]
    rows += [row(f, 100, 3, 12) for f in range(4)]
    team = team_records(pd.DataFrame(rows), range(1, 7))
    assert set(team.raw_track_id) == set(range(1, 7))
    assert team.groupby("frame_number").size().max() == 6


def test_short_track_fragment_recovers_but_long_gap_stays_missing():
    data = pd.DataFrame([row(0, 10, 3), row(1, 20, 3.05), row(120, 99, 3.1)])
    team = team_records(data, [10])
    assert team.raw_track_id.tolist() == [10, 20]
    assert team.track_id.tolist() == [1, 1]


def test_another_locked_players_raw_id_cannot_be_borrowed():
    data = pd.DataFrame([row(0, 10, 3), row(0, 20, 4), row(1, 20, 3.05)])
    team = team_records(data, [10, 20])
    assert team[team.raw_track_id == 20].track_id.unique().tolist() == [2]


def test_different_uniform_fragment_is_not_adopted():
    first = row(0, 10, 3)
    first["appearance_hist"] = [1.0, 0.0]
    stranger = row(1, 20, 3.05)
    stranger["appearance_hist"] = [0.0, 1.0]
    result = team_records(pd.DataFrame([first, stranger]), [10])
    assert result.raw_track_id.tolist() == [10]


def test_original_id_can_recover_long_gap_with_matching_appearance():
    rows = [row(0, 10, 3), row(120, 10, 3.5)]
    for item in rows:
        item["appearance_hist"] = [1.0, 0.0]
    assert team_records(pd.DataFrame(rows), [10]).frame_number.tolist() == [0, 120]


def test_locked_player_can_step_outside_sideline_without_roster_replacement():
    rows = [row(f, 10, 9.7 + f * 0.05) for f in range(10)]
    assert len(team_records(pd.DataFrame(rows), [10])) == 10


def image_row(frame, raw, px, py=200, hist=None, y=4):
    return dict(
        row(frame, raw, 4, y),
        bbox_center_x=px,
        bbox_center_y=py,
        bbox_y1=py - 100,
        bbox_y2=py + 100,
        appearance_hist=hist if hist is not None else [1.0, 0.0],
    )


def test_original_uniform_prevents_adaptive_drift_onto_opponent():
    rows = [image_row(0, 10, 200)]
    for frame in range(1, 20):
        rows.append(image_row(frame, 10, 200 + frame, hist=[0.0, 1.0]))
        rows.append(image_row(frame, 20, 201 + frame))
    team = team_records(pd.DataFrame(rows), [10])
    assert team[team.frame_number.gt(0)].raw_track_id.eq(20).all()


def test_airborne_selected_player_survives_floor_projection_past_net():
    rows = [image_row(0, 10, 200, y=8)]
    rows += [image_row(f, 10, 200, py=200 - f * 3, y=12) for f in range(1, 10)]
    team = team_records(pd.DataFrame(rows), [10])
    assert len(team) == len(rows)


def test_same_raw_id_cannot_teleport_across_image():
    rows = [image_row(0, 10, 200), image_row(1, 10, 700)]
    assert len(team_records(pd.DataFrame(rows), [10])) == 1


def test_manual_identity_anchor_recovers_a_long_gap():
    rows = [row(0, 10, 3)] + [row(f, 90, 5) for f in range(120, 130)]
    anchors = [dict(frame_number=120, player_id="P1", raw_track_id=90)]
    result = team_records(pd.DataFrame(rows), [10], identity_anchors=anchors)
    assert len(result) == 11
    assert result[result.frame_number.eq(120)].identity_method.item() == "manual_anchor"
    assert result.track_id.eq(1).all()


def test_manual_swap_preserves_exclusive_roster_ownership():
    rows = [row(f, raw, x) for f in range(8) for raw, x in [(10, 3), (20, 4)]]
    anchors = [
        dict(frame_number=3, player_id="P1", raw_track_id=20),
        dict(frame_number=3, player_id="P2", raw_track_id=10),
    ]
    result = team_records(pd.DataFrame(rows), [10, 20], identity_anchors=anchors)
    assert (
        result[result.frame_number.ge(3) & result.raw_track_id.eq(20)]
        .roster_id.eq("P1")
        .all()
    )
    assert result.groupby(["frame_number", "roster_id"]).size().max() == 1


def test_invalid_identity_anchor_fails_instead_of_silently_disappearing():
    with pytest.raises(ValueError, match="no matching"):
        team_records(
            pd.DataFrame([row(0, 10, 3)]),
            [10],
            identity_anchors=[dict(frame_number=5, player_id="P1", raw_track_id=90)],
        )
