"""Local-first website API with isolated sessions and background inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4, UUID
import json
import logging
import zipfile

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict

from .calibration import (
    validate_corner_points,
    compute_homography,
    map_pixel_to_court,
    map_court_to_pixel,
    court_line_segments,
)
from .camera_3d import build_projection_matrix, estimate_height_above_ground
from .config import PROJECT_ROOT, OUTPUT_DIR, UPLOADS_DIR
from .pipeline import track_preview, analyse, json_records
from .precision import evaluate_ball_labels
from .roster import ROSTER_ORDER
from .stat_sheet import EVENTS, build_stat_sheet
from .video_utils import read_video_metadata, extract_frame, is_supported_video

app = FastAPI(title="AI Volleyball Performance Analyzer", version="3.1.0")
WEB_DIR = PROJECT_ROOT / "web"
SESSION_ROOT = OUTPUT_DIR / "sessions"
SESSIONS = {}
LOCK = RLock()
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="volleyball")
MAX_UPLOAD = 2 * 1024**3
logger = logging.getLogger(__name__)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Settings(Input):
    player_model: Literal["yolo26s.pt", "yolov8n.pt", "custom/local"] = "yolo26s.pt"
    confidence: float = Field(0.35, ge=0.1, le=0.9)
    ball_confidence: float = Field(0.5, ge=0.05, le=0.9)
    tiled_ball: bool = True
    ball_backend: Literal["temporal", "yolo"] = "temporal"
    tracker: Literal["botsort", "bytetrack"] = "botsort"
    duration_seconds: float = Field(0, ge=0, le=3600)
    selected_player_id: int = Field(1, ge=1, le=6)


class Calibration(Input):
    frame_number: int = Field(0, ge=0)
    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    net_points: list[tuple[float, float]] = Field(default_factory=list, max_length=2)
    net_height_m: float = Field(2.43, ge=1, le=3)


class Roster(Input):
    frame_number: int = Field(ge=0)
    track_ids: list[int] = Field(min_length=6, max_length=6)
    jerseys: list[str] = Field(
        default_factory=lambda: [""] * 6, min_length=6, max_length=6
    )


class Review(Input):
    id: str = Field(max_length=80)
    player_id: Literal["P1", "P2", "P3", "P4", "P5", "P6"]
    event: str = Field(max_length=40)
    reviewed: bool


class IdentityAnchor(Input):
    frame_number: int = Field(ge=0)
    player_id: Literal["P1", "P2", "P3", "P4", "P5", "P6"]
    raw_track_id: int = Field(ge=1)


class Measurement(Input):
    frame_number: int = Field(ge=0)
    player_id: Literal["P1", "P2", "P3", "P4", "P5", "P6"]
    ball_pixel: tuple[float, float]
    ground_pixel: tuple[float, float]
    action: Literal["Set", "Attack", "Pass", "Block"] = "Set"


class BallLabel(Input):
    frame_number: int = Field(ge=0)
    visible: bool = True
    x: float | None = None
    y: float | None = None
    radius_px: float = Field(8, ge=2, le=100)


class StatEvent(Input):
    player_id: Literal["P1", "P2", "P3", "P4", "P5", "P6"]
    event: str = Field(max_length=40)
    timestamp_seconds: float = Field(ge=0)


def get_session(session_id):
    try:
        if str(UUID(session_id)) != session_id:
            raise ValueError()
    except ValueError:
        raise HTTPException(404, "Video session not found.")
    with LOCK:
        if session_id not in SESSIONS:
            path = SESSION_ROOT / session_id / "session.json"
            if not path.is_file():
                raise HTTPException(
                    404, "Video session not found. Upload a clip to begin."
                )
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("job", {}).get("state") in {"running", "queued"}:
                state["job"] = dict(
                    state="error",
                    message="Server restarted during processing. Run the job again.",
                    progress=0,
                )
            SESSIONS[session_id] = state
        return SESSIONS[session_id]


def output_dir(state):
    return SESSION_ROOT / state["id"]


def analysis_dir(state):
    generation = state.get("generation")
    return output_dir(state) / generation if generation else output_dir(state)


def video_path(state):
    return UPLOADS_DIR / state["id"] / ("video" + state["suffix"])


def persist(state):
    path = output_dir(state) / "session.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def idle(state):
    if state.get("job", {}).get("state") in {"running", "queued"}:
        raise HTTPException(
            409, "This video is processing. Cancel or wait before changing inputs."
        )


def check_frame(state, number):
    if not 0 <= number < state["metadata"]["frame_count"]:
        raise HTTPException(422, "Frame is outside the video.")


def check_pixel(state, point):
    if (
        not 0 <= point[0] < state["metadata"]["width"]
        or not 0 <= point[1] < state["metadata"]["height"]
    ):
        raise HTTPException(422, "Point must be inside the video frame.")


@app.middleware("http")
async def local_origin(request: Request, call_next):
    if request.url.path == "/api/videos" and request.method == "POST":
        size = request.headers.get("content-length", "0")
        if size.isdigit() and int(size) > MAX_UPLOAD + 1024**2:
            return JSONResponse(
                {"detail": "Video exceeds the 2 GB limit."}, status_code=413
            )
    origin = request.headers.get("origin")
    if (
        request.method not in {"GET", "HEAD", "OPTIONS"}
        and origin
        and origin.rstrip("/") != str(request.base_url).rstrip("/")
    ):
        return JSONResponse(
            {"detail": "Cross-origin writes are not allowed."}, status_code=403
        )
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    return {"status": "ok", "version": app.version, "events": EVENTS}


@app.post("/api/videos", status_code=201)
async def upload(file: UploadFile):
    if not is_supported_video(file.filename or ""):
        await file.close()
        raise HTTPException(415, "Use an MP4, MOV, AVI or MKV video.")
    identity = str(uuid4())
    suffix = Path(file.filename).suffix.lower()
    folder = UPLOADS_DIR / identity
    folder.mkdir(parents=True)
    path = folder / ("video" + suffix)
    total = 0
    try:
        with path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD:
                    raise HTTPException(413, "Video exceeds the 2 GB limit.")
                target.write(chunk)
        metadata = read_video_metadata(path)
        if (
            metadata["frame_count"] < 1
            or not np.isfinite(metadata["fps"])
            or metadata["fps"] <= 0
            or not 1 <= metadata["width"] <= 8192
            or not 1 <= metadata["height"] <= 8192
        ):
            raise ValueError("Invalid video metadata.")
    except Exception as exc:
        path.unlink(missing_ok=True)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            422, "Video cannot be decoded. Export an H.264 MP4 and try again."
        ) from exc
    finally:
        await file.close()
    state = dict(
        id=identity,
        name=Path(file.filename).name,
        suffix=suffix,
        metadata=metadata,
        settings=Settings().model_dump(),
        job=dict(state="idle", progress=0, message="Video ready"),
        labels=[],
    )
    with LOCK:
        SESSIONS[identity] = state
        persist(state)
    return state


@app.get("/api/videos/{identity}")
def session(identity: str):
    state = get_session(identity)
    with LOCK:
        lines = []
        if state.get("calibration"):
            _, inverse = compute_homography(state["calibration"]["corners"])
            lines = [
                map_court_to_pixel([a, b], inverse).tolist()
                for a, b, _ in court_line_segments()
            ]
        return {
            **{k: v for k, v in state.items() if k not in {"preview", "results"}},
            "has_preview": "preview" in state,
            "has_results": "results" in state,
            "court_lines": lines,
        }


@app.get("/api/videos/{identity}/frame")
def frame(identity: str, number: int = 0):
    state = get_session(identity)
    check_frame(state, number)
    pixels = extract_frame(video_path(state), number)
    if pixels is None:
        raise HTTPException(422, "Frame could not be decoded. Select a nearby frame.")
    ok, encoded = cv2.imencode(".jpg", pixels)
    if not ok:
        raise HTTPException(500, "Frame encoding failed.")
    return Response(encoded.tobytes(), media_type="image/jpeg")


@app.put("/api/videos/{identity}/calibration")
def calibrate(identity: str, data: Calibration):
    state = get_session(identity)
    with LOCK:
        idle(state)
        check_frame(state, data.frame_number)
        m = state["metadata"]
        ok, message = validate_corner_points(data.corners, (m["height"], m["width"]))
        if not ok:
            raise HTTPException(422, message)
        _, inverse = compute_homography(data.corners)
        error = None
        if len(data.net_points) == 1:
            raise HTTPException(422, "Select both net endpoints or leave both unset.")
        for point in data.net_points:
            check_pixel(state, point)
        if data.net_points:
            try:
                _, error = build_projection_matrix(
                    inverse, data.net_points, data.net_height_m
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            ground_net = map_court_to_pixel([(0, 9), (9, 9)], inverse)
            if (
                any(
                    top[1] >= bottom[1] - 5
                    for top, bottom in zip(data.net_points, ground_net)
                )
                or error > 5
            ):
                raise HTTPException(
                    422,
                    "Net tape must be above the centre line at both sidelines; fit error must be under 5 px.",
                )
        state["calibration"] = data.model_dump()
        for key in (
            "preview",
            "roster",
            "results",
            "identity_anchors",
            "identity_dirty",
        ):
            state.pop(key, None)
        state["job"] = dict(state="idle", progress=0, message="Calibration saved")
        persist(state)
        lines = [
            map_court_to_pixel([a, b], inverse).tolist()
            for a, b, _ in court_line_segments()
        ]
        return dict(lines=lines, net_fit_error_px=error)


def run_job(state, kind):
    def progress(amount, message):
        with LOCK:
            if state["job"].get("cancel"):
                raise InterruptedError(
                    "Processing cancelled. Existing exports remain on disk."
                )
            state["job"].update(
                state="running", progress=round(amount, 4), message=message
            )

    temporary = None
    try:
        progress(0, "Loading neural models; first use may download weights")
        if kind == "preview":
            rows, source = track_preview(
                video_path(state),
                state["calibration"],
                state["settings"],
                state["metadata"],
                progress,
            )
            with LOCK:
                state["preview"] = json_records(pd.DataFrame(rows))
                state["player_model_source"] = Path(source).name
        else:
            saved_rows = None
            reviewed = []
            if kind == "repair":
                saved_rows = read_player_candidates(state)
                reviewed = [
                    dict(c) for c in state["results"]["contacts"] if c.get("Reviewed")
                ]
            temporary = TemporaryDirectory(prefix="analysis-", dir=output_dir(state))
            destination = Path(temporary.name)
            result = analyse(
                video_path(state),
                destination,
                state["calibration"],
                state["settings"],
                state["roster"],
                state["metadata"],
                progress,
                player_rows=saved_rows,
                identity_anchors=state.get("identity_anchors", []),
            )
            with LOCK:
                progress(0.99, "Publishing completed analysis")
                if reviewed:
                    result["contacts"] = preserve_reviewed_contacts(
                        result["contacts"], reviewed
                    )
                # Publish through one persisted generation pointer. Failed or
                # cancelled jobs cannot mix new CSVs with the previous video.
                generation = "analysis-" + str(uuid4())
                destination.rename(output_dir(state) / generation)
                updated = dict(
                    state, generation=generation, results=result, identity_dirty=False
                )
                write_reviews(updated)
                updated["job"] = dict(
                    state="done", progress=1, message=kind + " complete", kind=kind
                )
                persist(updated)
                state.clear()
                state.update(updated)
        with LOCK:
            state["job"] = dict(
                state="done", progress=1, message=kind + " complete", kind=kind
            )
            persist(state)
    except Exception as exc:
        logger.exception("%s failed for session %s", kind, state["id"])
        with LOCK:
            state["job"] = dict(
                state="cancelled" if isinstance(exc, InterruptedError) else "error",
                progress=0,
                message=str(exc)[:1000],
                kind=kind,
            )
            persist(state)
    finally:
        if temporary is not None:
            temporary.cleanup()


def preserve_reviewed_contacts(generated, reviewed):
    kept = [dict(contact) for contact in reviewed]
    for contact in kept:
        if contact["id"].startswith("contact-"):
            contact["id"] = "reviewed-" + contact["id"]
    generated = [
        c
        for c in generated
        if not any(
            c["player_id"] == r["player_id"]
            and abs(c["frame_number"] - r["frame_number"]) <= 2
            for r in kept
        )
    ]
    return sorted(generated + kept, key=lambda c: c["timestamp_seconds"])


@app.post("/api/videos/{identity}/jobs/{kind}", status_code=202)
def start_job(identity: str, kind: Literal["preview", "analysis"], settings: Settings):
    state = get_session(identity)
    with LOCK:
        idle(state)
        if "calibration" not in state:
            raise HTTPException(409, "Save court calibration first.")
        if kind == "analysis" and "roster" not in state:
            raise HTTPException(409, "Lock the six-player roster first.")
        if kind == "analysis" and state.get("identity_anchors"):
            raise HTTPException(
                409,
                "Saved identity corrections refer to existing detections. Use Rebuild analysis. "
                "For a different processing interval or fresh detections, rerun preview and lock the roster again.",
            )
        if kind == "analysis" and any(
            settings.model_dump()[key] != state["settings"][key]
            for key in ("player_model", "confidence", "tracker")
        ):
            raise HTTPException(
                409,
                "Settings changed. Rerun preview and lock the roster so raw identities match.",
            )
        state["settings"] = settings.model_dump()
        if kind == "preview":
            for key in (
                "preview",
                "roster",
                "results",
                "identity_anchors",
                "identity_dirty",
            ):
                state.pop(key, None)
        state["job"] = dict(
            state="queued", progress=0, message="Waiting for analysis worker", kind=kind
        )
        persist(state)
        WORKER.submit(run_job, state, kind)
        return dict(state["job"])


@app.post("/api/videos/{identity}/cancel")
def cancel(identity: str):
    state = get_session(identity)
    with LOCK:
        state["job"]["cancel"] = True
    return {"status": "cancellation requested"}


@app.get("/api/videos/{identity}/preview")
def preview(identity: str):
    state = get_session(identity)
    if "preview" not in state:
        raise HTTPException(409, "Run the tracking preview first.")
    return json_records(pd.DataFrame(state["preview"]))


@app.put("/api/videos/{identity}/roster")
def roster(identity: str, data: Roster):
    state = get_session(identity)
    with LOCK:
        idle(state)
        if len(set(data.track_ids)) != 6:
            raise HTTPException(422, "Choose six different players.")
        rows = [
            r
            for r in state.get("preview", [])
            if r["frame_number"] == data.frame_number
        ]
        near = {
            r["track_id"]
            for r in rows
            if r["court_x_m"] is not None
            and -0.75 <= r["court_x_m"] <= 9.75
            and -1.5 <= r["court_y_m"] <= 9
        }
        if not set(data.track_ids).issubset(near):
            raise HTTPException(
                422,
                "All six must be visible in the near half on the selected preview frame.",
            )
        if any(len(label) > 12 for label in data.jerseys):
            raise HTTPException(422, "Jersey labels must be at most 12 characters.")
        state["roster"] = data.model_dump()
        state.pop("results", None)
        state.pop("identity_anchors", None)
        state.pop("identity_dirty", None)
        persist(state)
        return state["roster"]


@app.get("/api/videos/{identity}/results")
def results(identity: str):
    state = get_session(identity)
    if "results" not in state:
        raise HTTPException(409, "Generate analysis first.")
    return {
        **state["results"],
        "stat_sheet": state.get("stat_sheet", []),
        "evaluation": evaluate_ball_labels(state["labels"], state["results"]["ball"]),
    }


def read_player_candidates(state):
    path = analysis_dir(state) / "player_candidates.json"
    if "results" not in state or not path.is_file():
        raise HTTPException(409, "Run analysis once to enable identity corrections.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/videos/{identity}/candidates")
def candidates(identity: str, number: int):
    state = get_session(identity)
    check_frame(state, number)
    rows = [r for r in read_player_candidates(state) if r["frame_number"] == number]
    fields = (
        "frame_number",
        "track_id",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "court_x_m",
        "court_y_m",
    )
    return json_records(pd.DataFrame([{k: r.get(k) for k in fields} for r in rows]))


@app.put("/api/videos/{identity}/identity")
def save_identity(identity: str, data: IdentityAnchor):
    state = get_session(identity)
    with LOCK:
        idle(state)
        check_frame(state, data.frame_number)
        rows = read_player_candidates(state)
        if (
            not state["results"]["analysed_start_frame"]
            <= data.frame_number
            < state["results"]["analysed_end_frame"]
        ):
            raise HTTPException(422, "Choose a frame inside the analysed interval.")
        match = next(
            (
                r
                for r in rows
                if r["frame_number"] == data.frame_number
                and r["track_id"] == data.raw_track_id
            ),
            None,
        )
        if (
            match is None
            or any(
                match.get(k) is None or not np.isfinite(match[k])
                for k in ("court_x_m", "court_y_m")
            )
            or not (-2 <= match["court_x_m"] <= 11 and -3 <= match["court_y_m"] <= 18)
        ):
            raise HTTPException(422, "Select a detected court player on this frame.")
        anchors = state.get("identity_anchors", [])
        if any(
            a["frame_number"] == data.frame_number
            and a["raw_track_id"] == data.raw_track_id
            and a["player_id"] != data.player_id
            for a in anchors
        ):
            raise HTTPException(
                409,
                "This detection is already assigned to another player at this frame.",
            )
        anchors = [
            a
            for a in anchors
            if (a["frame_number"], a["player_id"])
            != (data.frame_number, data.player_id)
        ]
        state["identity_anchors"] = sorted(
            anchors + [data.model_dump()],
            key=lambda a: (a["frame_number"], a["player_id"]),
        )
        state["identity_dirty"] = True
        persist(state)
        return state["identity_anchors"]


@app.delete("/api/videos/{identity}/identity")
def delete_identity(
    identity: str,
    frame_number: int,
    player_id: Literal["P1", "P2", "P3", "P4", "P5", "P6"],
):
    state = get_session(identity)
    with LOCK:
        idle(state)
        check_frame(state, frame_number)
        state["identity_anchors"] = [
            a
            for a in state.get("identity_anchors", [])
            if (a["frame_number"], a["player_id"]) != (frame_number, player_id)
        ]
        state["identity_dirty"] = True
        persist(state)
        return state["identity_anchors"]


@app.post("/api/videos/{identity}/identity/rebuild", status_code=202)
def rebuild_identity(identity: str):
    state = get_session(identity)
    with LOCK:
        idle(state)
        read_player_candidates(state)
        state["job"] = dict(
            state="queued",
            progress=0,
            message="Rebuilding corrected identities",
            kind="repair",
        )
        persist(state)
        WORKER.submit(run_job, state, "repair")
        return dict(state["job"])


def write_reviews(state):
    contacts = state["results"]["contacts"]
    events = [
        dict(
            Player=c["player_id"],
            Event=c.get("Event", ""),
            Reviewed=c.get("Reviewed", False),
        )
        for c in contacts
    ]
    table = build_stat_sheet(events, ROSTER_ORDER)
    state["stat_sheet"] = json_records(table)
    table.to_csv(analysis_dir(state) / "reviewed_stat_sheet.csv", index=False)
    pd.DataFrame(contacts).to_csv(
        analysis_dir(state) / "ball_contacts.csv", index=False
    )


@app.put("/api/videos/{identity}/review")
def review(identity: str, data: Review):
    state = get_session(identity)
    with LOCK:
        idle(state)
        if data.event and data.event not in EVENTS:
            raise HTTPException(422, "Choose a valid volleyball stat-sheet event.")
        contact = next(
            (
                c
                for c in state.get("results", {}).get("contacts", [])
                if c["id"] == data.id
            ),
            None,
        )
        if contact is None:
            raise HTTPException(404, "Contact not found.")
        contact.update(
            player_id=data.player_id, Event=data.event, Reviewed=data.reviewed
        )
        write_reviews(state)
        persist(state)
        return state["stat_sheet"]


@app.post("/api/videos/{identity}/events")
def stat_event(identity: str, data: StatEvent):
    state = get_session(identity)
    with LOCK:
        idle(state)
        if "results" not in state:
            raise HTTPException(409, "Generate analysis first.")
        if (
            data.event not in EVENTS
            or data.timestamp_seconds >= state["metadata"]["duration_seconds"]
        ):
            raise HTTPException(
                422, "Choose a valid event and a time inside the video."
            )
        contact = dict(
            id=str(uuid4()),
            player_id=data.player_id,
            frame_number=int(data.timestamp_seconds * state["metadata"]["fps"]),
            timestamp_seconds=data.timestamp_seconds,
            Event=data.event,
            Reviewed=True,
            action_guess="Manual stat event",
            contact_height_estimate_m=None,
            confidence_note="Human-reviewed event, no automatic height estimate.",
        )
        state["results"]["contacts"].append(contact)
        write_reviews(state)
        persist(state)
        return contact


@app.post("/api/videos/{identity}/measurements")
def measure(identity: str, data: Measurement):
    state = get_session(identity)
    with LOCK:
        idle(state)
        if "results" not in state:
            raise HTTPException(409, "Generate analysis first.")
        check_frame(state, data.frame_number)
        for point in (data.ball_pixel, data.ground_pixel):
            check_pixel(state, point)
        c = state["calibration"]
        if len(c["net_points"]) != 2:
            raise HTTPException(409, "Height needs both calibrated net-tape endpoints.")
        h, inverse = compute_homography(c["corners"])
        p, _ = build_projection_matrix(inverse, c["net_points"], c["net_height_m"])
        ground = map_pixel_to_court([data.ground_pixel], h)[0]
        height, residual = estimate_height_above_ground(
            p, tuple(ground), data.ball_pixel
        )
        if height is None or residual > 8:
            raise HTTPException(
                422,
                "No reliable vertical fit. Ground point must be directly beneath the ball; this camera may not support height.",
            )
        contact = dict(
            id=str(uuid4()),
            frame_number=data.frame_number,
            timestamp_seconds=data.frame_number / state["metadata"]["fps"],
            player_id=data.player_id,
            action_guess=data.action + " (manual)",
            contact_height_estimate_m=round(height, 3),
            height_reprojection_error_px=round(residual, 2),
            court_x_m=float(ground[0]),
            court_y_m=float(ground[1]),
            ball_pixel=list(data.ball_pixel),
            ground_pixel=list(data.ground_pixel),
            confidence_note="Manually located ball and assumed vertical ground point; approximate height.",
            Reviewed=True,
            Event="",
        )
        state["results"]["contacts"].append(contact)
        write_reviews(state)
        persist(state)
        return contact


@app.put("/api/videos/{identity}/labels")
def label(identity: str, data: BallLabel):
    state = get_session(identity)
    with LOCK:
        idle(state)
        check_frame(state, data.frame_number)
        if data.visible:
            if data.x is None or data.y is None:
                raise HTTPException(422, "Visible ball needs pixel coordinates.")
            check_pixel(state, (data.x, data.y))
        state["labels"] = [
            l for l in state["labels"] if l["frame_number"] != data.frame_number
        ] + [data.model_dump()]
        pd.DataFrame(state["labels"]).to_csv(
            output_dir(state) / "ball_labels.csv", index=False
        )
        persist(state)
        return evaluate_ball_labels(
            state["labels"], state.get("results", {}).get("ball", [])
        )


FILES = {
    "annotated_video.mp4",
    "player_tracking.csv",
    "team_players.csv",
    "ball_tracking.csv",
    "ball_contacts.csv",
    "reviewed_stat_sheet.csv",
    "top_down_court.png",
    "ball_labels.csv",
    "analysis_manifest.json",
}


@app.get("/api/videos/{identity}/files/{name}")
def download(identity: str, name: str):
    state = get_session(identity)
    folder = output_dir(state) if name == "ball_labels.csv" else analysis_dir(state)
    if name not in FILES or not (folder / name).is_file():
        raise HTTPException(404, "Output file not available.")
    if name != "ball_labels.csv" and "results" not in state:
        raise HTTPException(
            409, "Outputs no longer match the inputs. Generate analysis again."
        )
    return FileResponse(folder / name, filename=name)


@app.get("/api/videos/{identity}/bundle")
def bundle(identity: str):
    state = get_session(identity)
    idle(state)
    if state.get("identity_dirty"):
        raise HTTPException(
            409, "Rebuild the saved identity corrections before exporting."
        )
    if "results" not in state:
        raise HTTPException(409, "Generate analysis first.")
    path = analysis_dir(state) / "analysis.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(FILES):
            source = (
                output_dir(state) if name == "ball_labels.csv" else analysis_dir(state)
            ) / name
            if source.is_file():
                archive.write(source, name)
    return FileResponse(path, filename="volleyball_analysis.zip")


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
