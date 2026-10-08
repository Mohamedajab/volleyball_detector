import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src import web_api as api


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "SESSION_ROOT", tmp_path / "output")
    monkeypatch.setattr(api, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api, "SESSIONS", {})
    return TestClient(api.app)


@pytest.fixture
def uploaded(client, tmp_path):
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for _ in range(12):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    response = client.post(
        "/api/videos", files={"file": ("clip.avi", path.read_bytes(), "video/avi")}
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_upload_and_frame_decode(client, uploaded):
    identity = uploaded["id"]
    assert uploaded["metadata"]["frame_count"] == 12
    assert (
        client.get(f"/api/videos/{identity}/frame?number=0").headers["content-type"]
        == "image/jpeg"
    )
    assert client.get(f"/api/videos/{identity}/frame?number=12").status_code == 422


def test_unsupported_corrupt_and_cross_origin_uploads(client):
    assert (
        client.post("/api/videos", files={"file": ("foo.txt", b"bad")}).status_code
        == 415
    )
    assert (
        client.post("/api/videos", files={"file": ("foo.mp4", b"bad")}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/videos",
            headers={"Origin": "https://untrusted.example"},
            files={"file": ("foo.avi", b"bad")},
        ).status_code
        == 403
    )


def test_calibration_required_and_crossed_points_rejected(client, uploaded):
    base = f"/api/videos/{uploaded['id']}"
    assert client.post(base + "/jobs/preview", json={}).status_code == 409
    assert (
        client.put(
            base + "/calibration",
            json={"corners": [[20, 20], [250, 200], [250, 20], [20, 200]]},
        ).status_code
        == 422
    )
    response = client.put(
        base + "/calibration",
        json={"corners": [[20, 220], [300, 220], [250, 30], [70, 30]]},
    )
    assert response.status_code == 200 and len(response.json()["lines"]) == 7


def seed_preview(uploaded):
    state = api.get_session(uploaded["id"])
    state["preview"] = [
        dict(frame_number=0, track_id=p, court_x_m=p, court_y_m=4) for p in range(1, 8)
    ]
    return state


def test_roster_is_exactly_six_unique_visible_teammates(client, uploaded):
    state = seed_preview(uploaded)
    base = f"/api/videos/{uploaded['id']}/roster"
    assert (
        client.put(
            base, json=dict(frame_number=0, track_ids=[1, 2, 3, 4, 5, 5])
        ).status_code
        == 422
    )
    assert (
        client.put(
            base, json=dict(frame_number=0, track_ids=[1, 2, 3, 4, 5])
        ).status_code
        == 422
    )
    state["preview"][-1]["court_y_m"] = 12
    assert (
        client.put(
            base, json=dict(frame_number=0, track_ids=[1, 2, 3, 4, 5, 7])
        ).status_code
        == 422
    )
    assert (
        client.put(
            base, json=dict(frame_number=0, track_ids=[1, 2, 3, 4, 5, 6])
        ).status_code
        == 200
    )


def test_unknown_session_and_private_paths_are_not_served(client, uploaded):
    assert client.get("/api/videos/not-a-uuid").status_code == 404
    assert (
        client.get(f"/api/videos/{uploaded['id']}/files/session.json").status_code
        == 404
    )


def test_manual_event_and_review_persist_correct_stat_sheet(client, uploaded):
    state = seed_preview(uploaded)
    state["results"] = dict(contacts=[], ball=[])
    base = f"/api/videos/{uploaded['id']}"
    response = client.post(
        base + "/events", json=dict(player_id="P1", event="Kill", timestamp_seconds=0.1)
    )
    assert response.status_code == 200, response.text
    assert state["stat_sheet"][0]["Kills"] == 1
    contact = response.json()
    assert (
        client.put(
            base + "/review",
            json=dict(id=contact["id"], player_id="P1", event="Kill", reviewed=False),
        ).status_code
        == 200
    )
    assert state["stat_sheet"][0]["Kills"] == 0
    assert (
        client.post(
            base + "/events",
            json=dict(player_id="P1", event="Kill", timestamp_seconds=100),
        ).status_code
        == 422
    )
    assert client.get(base + "/files/reviewed_stat_sheet.csv").status_code == 200


def test_labels_score_only_reviewed_frames(client, uploaded):
    state = api.get_session(uploaded["id"])
    state["results"] = dict(ball=[], contacts=[])
    base = f"/api/videos/{uploaded['id']}"
    result = client.put(
        base + "/labels", json=dict(frame_number=0, visible=True, x=30, y=40)
    ).json()
    assert result["false_negatives"] == 1
    assert (
        client.put(base + "/labels", json=dict(frame_number=0, visible=False)).json()[
            "correct_absent"
        ]
        == 1
    )
    assert len(state["labels"]) == 1


def test_cancelled_job_is_recorded_not_silently_complete(client, uploaded):
    state = api.get_session(uploaded["id"])
    state["job"] = dict(state="queued", cancel=True)
    api.run_job(state, "preview")
    assert state["job"]["state"] == "cancelled"


def test_net_height_measurement_rejects_bad_vertical_fit(client, uploaded):
    state = api.get_session(uploaded["id"])
    base = f"/api/videos/{uploaded['id']}"
    result = client.put(
        base + "/calibration",
        json=dict(
            corners=[[20, 220], [300, 220], [300, 20], [20, 20]],
            net_points=[[20, 60], [300, 60]],
        ),
    )
    assert result.status_code == 200, result.text
    state["results"] = dict(contacts=[], ball=[])
    data = dict(
        frame_number=0, player_id="P1", ball_pixel=[160, 100], ground_pixel=[160, 180]
    )
    result = client.post(base + "/measurements", json=data)
    assert result.status_code == 200, result.text
    assert abs(result.json()["contact_height_estimate_m"] - 3.24) < 0.02
    data["ball_pixel"] = [140, 100]
    assert client.post(base + "/measurements", json=data).status_code == 422


def test_outputs_cannot_be_downloaded_after_inputs_changed(client, uploaded):
    state = api.get_session(uploaded["id"])
    path = api.output_dir(state) / "team_players.csv"
    path.write_text("old results", encoding="utf-8")
    assert (
        client.get(f"/api/videos/{uploaded['id']}/files/team_players.csv").status_code
        == 409
    )
